import argparse
from pathlib import Path
import shutil
import csv

def read_id_list(txt_path: Path) -> set[str]:
    ids = set()
    if txt_path.exists():
        for line in txt_path.read_text().splitlines():
            line = line.strip().replace("\ufeff", "")  # strip BOM(byte order makr, beginning of file in each line) if present
            if line and not line.startswith("#"):
                ids.add(line)
    return ids

def load_all_ids(root: Path, records_normal: Path | None, records_abnormal: Path | None):
    normal_ids, abnormal_ids = set(), set()


    if records_normal:
        normal_ids |= read_id_list(records_normal)
    if records_abnormal:
        abnormal_ids |= read_id_list(records_abnormal)


    for rec in root.rglob("RECORDS-normal"):
        normal_ids |= read_id_list(rec)
    for rec in root.rglob("RECORDS-abnormal"):
        abnormal_ids |= read_id_list(rec)

    return normal_ids, abnormal_ids

def main():
    p = argparse.ArgumentParser(description="Copy labeled WAVs into preprocessed/normal and preprocessed/murmurs and emit metadata.csv.")
    p.add_argument("--root", required=True, help="Root containing training-a ... training-f (recursively searched).")
    p.add_argument("--outdir", default="preprocessed")

    args = p.parse_args()

    root = Path(args.root).resolve()
    outdir = Path(args.outdir).resolve()
    out_normal = outdir / "normal"
    out_murmur = outdir / "murmurs"
    out_normal.mkdir(parents=True, exist_ok=True)
    out_murmur.mkdir(parents=True, exist_ok=True)

    rn = Path(args.records_normal).resolve() if args.records_normal else None
    ra = Path(args.records_abnormal).resolve() if args.records_abnormal else None

    normal_ids, abnormal_ids = load_all_ids(root, rn, ra)

    if args.verbose:
        print(f"Loaded normal IDs:   {len(normal_ids)}")
        print(f"Loaded abnormal IDs: {len(abnormal_ids)}")

    overlap = normal_ids & abnormal_ids   #(set intersection)
    if overlap:
        raise SystemExit(f"ERROR: IDs in both normal/abnormal: {sorted(overlap)[:10]} ...")

    wavs = list(root.rglob(f"*{args.ext.lower()}")) + list(root.rglob(f"*{args.ext.upper()}"))
    if args.verbose:
        print(f"Total WAVs discovered: {len(wavs)}")


    # Enhancement done by Chatgpt but not needed
    def id_to_label(stem: str) -> str | None:
        # exact or prefix match (handles a0007.wav, a0007_1.wav, a0007__2.wav)
        if stem in normal_ids : #  or any(stem == i or stem.startswith(i + "_") or stem.startswith(i + "__") for i in normal_ids)
            return "normal"
        if stem in abnormal_ids : # or any(stem == i or stem.startswith(i + "_") or stem.startswith(i + "__") for i in abnormal_ids)
            return "murmurs"
        return None

    rows, copied, unknown = [], 0, 0
    for wav in wavs:
        stem = wav.stem
        label = id_to_label(stem)
        if not label:
            unknown += 1
            continue
        target_dir = out_normal if label == "normal" else out_murmur
        target = target_dir / wav.name
        # dry run is not needed
        # if args.dry_run:
        #     print(f"[DRY] {wav} -> {target}")
        # else:
        shutil.copy2(wav, target)
        copied += 1
        rows.append([target.as_posix(), label, "murmur_interpret"])

    meta_csv = outdir / "metadata.csv"
    # if args.dry_run:
    #     print(f"[DRY] Would write {len(rows)} rows to {meta_csv}")
    # else:
    with meta_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", "source"])
            w.writerows(rows)

    print(f"Total WAVs scanned: {len(wavs)}")
    print(f"Copied: {copied} | Unknown (not in either list): {unknown}")
    print(f"Metadata rows: {len(rows)}")
    print(f"Metadata CSV: {meta_csv}")


if __name__ == "__main__":
    main()
