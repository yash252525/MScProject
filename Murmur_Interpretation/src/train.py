import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split



# Dataset
class NPYMelDataset(Dataset):
    def __init__(self, meta_df, label2idx, augment=None):
        self.df = meta_df.reset_index(drop=True)
        self.label2idx = label2idx  # labeling integer ID's
        self.augment = augment

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = np.load(row["feat_path"]).astype(np.float32)  # [n_mels, time]
        x = x[None, :, :]  # [1, n_mels, time] for 2D CNN
        if self.augment:
            x = self.augment(x)
        y = self.label2idx[row["label"]]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)



# Augmentations (SpecAugment)
class SpecAugment:
    def __init__(self, freq_mask_param=12, time_mask_param=24,
                 num_freq_masks=2, num_time_masks=2):
        self.fm = freq_mask_param # maxm idth (in mel bins)
        self.tm = time_mask_param# time frame
        self.nfm = num_freq_masks # separate freq masks
        self.ntm = num_time_masks# separate freq masks

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # x: [1, F, T] channel, freq(height), time(width)
        _, F, T = x.shape
        out = x.copy()
        # frequency masks
        for _ in range(self.nfm):
            f = np.random.randint(0, max(1, min(self.fm, F)))
            f0 = np.random.randint(0, max(1, F - f + 1))
            out[:, f0:f0 + f, :] = 0.0
        # time masks
        for _ in range(self.ntm):
            t = np.random.randint(0, max(1, min(self.tm, T)))
            t0 = np.random.randint(0, max(1, T - t + 1))
            out[:, :, t0:t0 + t] = 0.0
        return out



# Model (CRNN)
class CRNN(nn.Module):
    def __init__(self, n_classes: int, n_mels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d((2, 2)),
        )
        self.dropout = nn.Dropout(0.3)

        # After three (2x2) pools, freq dimension becomes n_mels // 8
        Fp = max(1, n_mels // 8)
        lstm_in = 128 * Fp
        # recurrence sequence modeler (Long term dependencies in sequential data)
        self.lstm = nn.LSTM(
            input_size=lstm_in, hidden_size=128, num_layers=1,
            batch_first=True, bidirectional=True
        )
        # making it BiLSTM as set bidirectional=True
        self.classifier = nn.Linear(128 * 2, n_classes)

    def forward(self, x):
        # x: [B, 1, n_mels, time] batch, channel
        feat = self.conv(x)   # [B, 128, F', T'] after 3 maxpool , channel should be 128
        feat = self.dropout(feat)
        B, C, Fp, Tp = feat.shape
        # RNN was expecting sequence in 2nd dimension
        feat_seq = feat.permute(0, 3, 1, 2).contiguous().view(B, Tp, C * Fp)
        out, _ = self.lstm(feat_seq)  # [B, T', 256]
        out = out.mean(dim=1)   # [B, 256]
        out = self.classifier(out)    # [B, n_classes]
        return out



# Loss: Focal Loss (precision bias via gamma)

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=3.0, reduction="mean"):

        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.reduction = reduction
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction="none")

    def forward(self, logits, targets):
        ce = self.ce(logits, targets)  # [B]
        with torch.no_grad():
            pt = torch.softmax(logits, dim=1).gather(1, targets.view(-1, 1)).squeeze(1).clamp_min(1e-8)
        loss = (1 - pt) ** self.gamma * ce
        return loss.mean() if self.reduction == "mean" else loss.sum()



# Helpers data loaders, class weights
def make_loaders(features_meta_csv: Path, cfg):
    df = pd.read_csv(features_meta_csv)
    classes = sorted(df["label"].unique().tolist())
    label2idx = {c: i for i, c in enumerate(classes)}

    # Stratified (by label) split — no patient grouping.
    test_size = cfg["test_split"]
    val_size = cfg["val_split"]
    seed = cfg["random_seed"]
    # training dataset, combined val+ test dataset
    df_train, df_temp = train_test_split(
        df, test_size=test_size + val_size, random_state=seed, stratify=df["label"]
    )
    rel_val = val_size / (test_size + val_size)
    df_val, df_test = train_test_split(
        df_temp, test_size=1 - rel_val, random_state=seed, stratify=df_temp["label"]
    )

    aug = None
    if cfg.get("specaug"):
        s = cfg["specaug"]
        aug = SpecAugment(
            freq_mask_param=int(s["freq_mask_param"]),
            time_mask_param=int(s["time_mask_param"]),
            num_freq_masks=int(s["num_freq_masks"]),
            num_time_masks=int(s["num_time_masks"]),
        )

    ds_train = NPYMelDataset(df_train, label2idx, augment=aug)
    ds_val   = NPYMelDataset(df_val,   label2idx, augment=None)
    ds_test  = NPYMelDataset(df_test,  label2idx, augment=None)

    # Balanced sampling for train
    counts = df_train["label"].value_counts().to_dict()
    weights = df_train["label"].apply(lambda l: 1.0 / counts[l]).values
    # Creates WeightedRandomSampler object
    sampler = WeightedRandomSampler(weights, num_samples=len(df_train), replacement=True)

    num_workers = int(cfg.get("num_workers", 4))
    bs = int(cfg["batch_size"])

    train_loader = DataLoader(ds_train, batch_size=bs, sampler=sampler,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(ds_val,   batch_size=bs, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(ds_test,  batch_size=bs, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, classes


def class_weights_from_loader(loader, n_classes):
    counts = torch.zeros(n_classes, dtype=torch.float32)
    for _, y in loader.dataset:
        counts[y] += 1
    weights = counts.sum() / (counts + 1e-6)
    weights = weights / weights.mean()
    return weights



# Core train/eval loops
def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    is_train = optimizer is not None
    model.train(is_train)
    losses, ys, ps = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        losses.append(loss.item())
        ps.append(logits.detach().cpu())
        ys.append(y.detach().cpu())

    y_true = torch.cat(ys).numpy()
    y_pred = torch.argmax(torch.cat(ps), dim=1).numpy()
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return float(np.mean(losses)), macro_f1


@torch.no_grad()
def collect_probs_and_labels(model, loader, device="cpu"):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device).float()
        logits = model(x)
        p = torch.softmax(logits, dim=1).cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    return np.vstack(probs), np.concatenate(labels)


def tune_murmur_threshold(val_probs, val_labels, murmur_idx,
                          search=np.linspace(0.45, 0.85, 81)):

    base_pred = val_probs.argmax(axis=1)
    best_t = 0.5
    best_f1 = f1_score(val_labels, base_pred, average="macro")

    # Precompute second-best indices
    top2 = np.argpartition(-val_probs, 2, axis=1)[:, :2]

    for t in search:
        pred = base_pred.copy()
        murmur_mask = (base_pred == murmur_idx) & (val_probs[:, murmur_idx] < t)
        # switch to the other top class when murmur prob is below threshold
        for i in np.where(murmur_mask)[0]:
            a, b = top2[i, 0], top2[i, 1]
            pred[i] = b if a == murmur_idx else a
        f1 = f1_score(val_labels, pred, average="macro")
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


def apply_murmur_threshold(test_probs, murmur_idx, t):
    base_pred = test_probs.argmax(axis=1)
    top2 = np.argpartition(-test_probs, 2, axis=1)[:, :2]
    murmur_mask = (base_pred == murmur_idx) & (test_probs[:, murmur_idx] < t)
    pred = base_pred.copy()
    for i in np.where(murmur_mask)[0]:
        a, b = top2[i, 0], top2[i, 1]
        pred[i] = b if a == murmur_idx else a
    return pred



# Main training routine
def train(cfg_path: str):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    feat_meta = Path(cfg["features_dir"]) / "features_meta.csv"
    if not feat_meta.exists():
        raise SystemExit(f"Features meta not found: {feat_meta} (run make_features.py first)")

    train_loader, val_loader, test_loader, classes = make_loaders(feat_meta, cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CRNN(n_classes=len(classes), n_mels=int(cfg["n_mels"])).to(device)

    # Class-weighted Focal Loss (precision bias via higher gamma)
    weights = class_weights_from_loader(train_loader, len(classes)).to(device)
    gamma = float(cfg.get("focal_gamma", 4.0))  # <- adjust in YAML if desired
    criterion = FocalLoss(weight=weights, gamma=gamma)

    optim = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="max", factor=0.5, patience=2
    )

    best_f1, best_path = -1.0, out_dir / "best.pt"
    patience, bad_epochs = int(cfg["patience"]), 0

    for epoch in range(1, int(cfg["epochs"]) + 1):
        tr_loss, tr_f1 = run_epoch(model, train_loader, criterion, optim, device=device)
        va_loss, va_f1 = run_epoch(model, val_loader, criterion, optimizer=None, device=device)

        print(f"Epoch {epoch:02d} | "
              f"train loss {tr_loss:.4f} f1 {tr_f1:.3f} | "
              f"val loss {va_loss:.4f} f1 {va_f1:.3f}")

        # LR schedule (manual log)
        old_lr = optim.param_groups[0]['lr']
        scheduler.step(va_f1)
        new_lr = optim.param_groups[0]['lr']
        if new_lr != old_lr:
            print(f"[scheduler] LR reduced: {old_lr:.6g} → {new_lr:.6g}")

        # Early stopping on val F1
        if va_f1 > best_f1:
            best_f1 = va_f1
            bad_epochs = 0
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes, "cfg": cfg},
                best_path.as_posix()
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping.")
                break

    # ---- Post-training: threshold tuning for "Murmur" ----
    ckpt = torch.load(best_path.as_posix(), map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    # Collect probabilities
    val_probs, val_labels   = collect_probs_and_labels(model, val_loader, device=device)
    test_probs, test_labels = collect_probs_and_labels(model, test_loader, device=device)

    # Locate murmur class index robustly
    classes = ckpt["classes"]
    murmur_aliases = {"Murmur", "Murmurs", "murmur", "murmurs"}
    murmur_idx = None
    for i, c in enumerate(classes):
        if c in murmur_aliases:
            murmur_idx = i
            break
    if murmur_idx is None:
        # fallback: try to guess by name
        try:
            murmur_idx = classes.index("Murmur")
        except ValueError:
            murmur_idx = 1  # assume second class

    # Tune threshold on validation set
    best_t, best_val_f1 = tune_murmur_threshold(val_probs, val_labels, murmur_idx)
    print(f"Tuned murmur threshold t={best_t:.2f} (val macro-F1={best_val_f1:.3f})")

    # Apply threshold on TutorialScripts set
    y_pred_thresh = apply_murmur_threshold(test_probs, murmur_idx, best_t)
    rep_thresh = classification_report(test_labels, y_pred_thresh, target_names=classes)
    print("\nClassification report (thresholded):\n")
    print(rep_thresh)

    # Save threshold, report, and checkpoint info
    (out_dir / "test_report_thresholded.txt").write_text(rep_thresh)
    (out_dir / "tuned_threshold.txt").write_text(f"murmur_threshold={best_t:.4f}\n")
    print(f"\nBest checkpoint: {best_path}")
    print(f"Saved: {out_dir / 'test_report_thresholded.txt'}")
    print(f"Saved: {out_dir / 'tuned_threshold.txt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
