import os, json, math, argparse, random
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, roc_auc_score

from dataset_pwg import PCGDatasetPWG

# model
class CRNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d((2,2)),
        )
        self.gru = nn.GRU(128*(128//8), 256, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(256, n_classes))
    def forward(self, x):
        # x: [B,1,M,T]
        h = self.conv(x)                 # [B,C,M',T']
        B,C,Mp,Tp = h.shape
        h = h.permute(0,3,1,2).contiguous().view(B, Tp, C*Mp)
        h,_ = self.gru(h)
        h = h.mean(dim=1)
        return self.head(h)

# losses
def focal_loss(logits, target, gamma=2.0, weight=None, label_smoothing=0.0):
    num_classes = logits.size(1)
    if target.dtype==torch.long:
        if label_smoothing>0:
            with torch.no_grad():
                true_dist = torch.zeros_like(logits)
                true_dist.fill_(label_smoothing/(num_classes-1))
                true_dist.scatter_(1, target.unsqueeze(1), 1.0-label_smoothing)
            pt = torch.softmax(logits,1)
            ce = -(true_dist*torch.log_softmax(logits,1)).sum(1)
        else:
            ce = F.cross_entropy(logits, target, reduction='none', weight=weight)
            pt = torch.softmax(logits,1).gather(1, target.unsqueeze(1)).squeeze(1)
            return ((1-pt)**gamma * ce).mean()
    else:
        raise ValueError("target must be Long for this simplified focal loss")
    pt = (pt*true_dist).sum(1)
    loss = ((1-pt)**gamma)*ce
    if weight is not None:
        w = weight[target]
        loss = loss*w
    return loss.mean()

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k:v.clone().detach() for k,v in model.state_dict().items()}
    def update(self, model):
        with torch.no_grad():
            for k,v in model.state_dict().items():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1-self.decay)
    def apply_to(self, model):
        model.load_state_dict(self.shadow, strict=False)

def make_class_weights(dataset, n_classes):
    counts = torch.zeros(n_classes)
    for _, y in dataset:
        counts[y] += 1
    w = counts.sum() / (counts + 1e-6)
    return w / w.mean()

def make_sampler(dataset, n_classes):
    counts = torch.zeros(n_classes)
    ys = []
    for _, y in dataset:
        counts[y] += 1; ys.append(y)
    class_w = counts.sum()/(counts+1e-6)
    weights = torch.tensor([class_w[y] for y in ys], dtype=torch.float32)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

# data split
def patient_id_from_path(p):
    b = os.path.basename(p)
    return b.split("_")[0]

def make_loaders(meta_csv, cfg):
    df = pd.read_csv(meta_csv)
    assert "filepath" in df.columns and "label" in df.columns
    if "patient_id" not in df.columns:
        df["patient_id"] = df["filepath"].apply(patient_id_from_path)

    classes = sorted(df["label"].unique().tolist())
    label2idx = {c:i for i,c in enumerate(classes)}
    df["y"] = df["label"].map(label2idx)

    gkf = GroupKFold(n_splits=int(cfg["kfolds"]))
    tr_idx, va_idx = list(gkf.split(df, df["y"], groups=df["patient_id"]))[0]
    df_tr, df_va = df.iloc[tr_idx], df.iloc[va_idx]

    ds_tr = PCGDatasetPWG(df_tr, cfg, training=True)
    ds_va = PCGDatasetPWG(df_va, cfg, training=False)

    sampler = make_sampler(ds_tr, len(classes)) if cfg.get("use_weighted_sampler", True) else None
    dl_tr = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=(sampler is None),
                       sampler=sampler, num_workers=cfg["num_workers"], pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=cfg["batch_size"], shuffle=False,
                       num_workers=cfg["num_workers"], pin_memory=True)

    return dl_tr, dl_va, classes

# train
def train_one(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    dl_tr, dl_va, classes = make_loaders(cfg["features_meta_csv"], cfg)
    model = CRNN(n_classes=len(classes)).to(device)
    ema = EMA(model, decay=float(cfg["ema_decay"]))

    if cfg["optimizer"].lower()=="adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    total_steps = cfg["epochs"]*len(dl_tr)
    warm = int(cfg["warmup_epochs"]*len(dl_tr))
    def lr_lambda(step):
        if step < warm: return (step+1)/max(1,warm)
        p = (step-warm)/max(1,total_steps-warm)
        return 0.5*(1+math.cos(math.pi*p))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    class_w = make_class_weights(dl_tr.dataset, len(classes)).to(device)
    gamma = float(cfg["focal_gamma"])
    label_smoothing = float(cfg["label_smoothing"])

    best_f1, best_path = -1.0, out_dir/"best.pt"
    patience, no_improve = int(cfg["early_stop_patience"]), 0

    step = 0
    for epoch in range(cfg["epochs"]):
        model.train()
        for x,y in dl_tr:
            x = x.to(device); y = y.to(device)


            if cfg["mixup_alpha"]>0:
                lam = np.random.beta(cfg["mixup_alpha"], cfg["mixup_alpha"])
                idx = torch.randperm(x.size(0)).to(device)
                x = lam*x + (1-lam)*x[idx]
                y_a, y_b = y, y[idx]
                logits = model(x)
                loss = lam*focal_loss(logits, y_a, gamma, class_w, label_smoothing) + \
                       (1-lam)*focal_loss(logits, y_b, gamma, class_w, label_smoothing)
            else:
                logits = model(x)
                loss = focal_loss(logits, y, gamma, class_w, label_smoothing)

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sch.step(); ema.update(model); step += 1

        #validate with EMA
        eval_model = CRNN(len(classes)).to(device)
        eval_model.load_state_dict(model.state_dict())
        ema.apply_to(eval_model)
        eval_model.eval()

        y_true, y_pred, y_prob = [], [], []
        with torch.no_grad():
            for x,y in dl_va:
                x = x.to(device)
                p = torch.softmax(eval_model(x),1).cpu().numpy()
                y_prob.append(p); y_true.extend(y.numpy()); y_pred.extend(p.argmax(1))
        y_prob = np.concatenate(y_prob,0)
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        murmur_idx = classes.index("Murmur") if "Murmur" in classes else 1
        try:
            auc = roc_auc_score((np.array(y_true)==murmur_idx).astype(int), y_prob[:,murmur_idx])
        except Exception:
            auc = float("nan")

        print(f"Epoch {epoch+1}: macroF1={macro_f1:.3f} murmurAUC={auc:.3f}")
        if macro_f1 > best_f1:
            best_f1 = macro_f1; no_improve = 0
            torch.save(eval_model.state_dict(), best_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stop.")
                break

    print(f"Best macroF1={best_f1:.3f}  saved={best_path}")
    # Write class index mapping for inference
    (Path(cfg["out_dir"])/"classes.json").write_text(json.dumps(classes, indent=2))
    return str(best_path), classes

# threshold tuning on val set
def tune_murmur_threshold_on_val(best_ckpt, cfg):
    # reuse validation split to select threshold
    dl_tr, dl_va, classes = make_loaders(cfg["features_meta_csv"], cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNN(n_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    model.eval()

    murmur_idx = classes.index("Murmur") if "Murmur" in classes else 1
    y_true, p_m = [], []
    with torch.no_grad():
        for x,y in dl_va:
            p = torch.softmax(model(x.to(device)),1).cpu().numpy()
            y_true.extend((y.numpy()==murmur_idx).astype(int))
            p_m.extend(p[:,murmur_idx])
    y_true = np.array(y_true); p_m = np.array(p_m)

    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.30, 0.80, 101):
        pred = (p_m >= t).astype(int)
        tp = np.sum((pred==1)&(y_true==1))
        fp = np.sum((pred==1)&(y_true==0))
        fn = np.sum((pred==0)&(y_true==1))
        prec = tp/max(1,tp+fp); rec = tp/max(1,tp+fn)
        f1 = 0.0 if prec+rec==0 else 2*prec*rec/(prec+rec)
        if f1>best_f1: best_f1, best_t = f1, t

    Path(cfg["tuned_threshold_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["tuned_threshold_path"]).write_text(f"murmur_threshold = {best_t:.3f}\n")
    print(f"Tuned murmur_threshold={best_t:.3f}  F1={best_f1:.3f}")


def load_yaml(path):
    import yaml
    with open(path,"r") as f: return yaml.safe_load(f)

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    best_ckpt, classes = train_one(cfg)
    tune_murmur_threshold_on_val(best_ckpt, cfg)
