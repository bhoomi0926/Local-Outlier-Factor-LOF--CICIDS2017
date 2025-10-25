#!/usr/bin/env python3
"""
run_lof_cic2017_raw.py

Batch LOF over CIC-IDS-2017 CSVs with *minimal* handling:
- No feature engineering
- No imputations
- No manual cleaning besides: keep numeric columns, drop non-finite rows, scale
- Binary labels: 0=Benign/Normal, 1=Attack (anything else)

Outputs (in working dir):
  Per file:
    <prefix>_<file_stem>_metrics.csv
    <prefix>_<file_stem>_confusion_matrix.csv
    <prefix>_<file_stem>_confusion_matrix.png
    <prefix>_<file_stem>_classification_report.csv
    <prefix>_<file_stem>_ROC_curve.png (if both classes present)
    <prefix>_<file_stem>_PR_curve.png  (if both classes present)
  Overall:
    <prefix>_overall_metrics.csv
    <prefix>_overall_confusion.csv
    <prefix>_overall_confusion.png
    <prefix>_overall_classification_report.csv
    <prefix>_batch_summary.csv

Example (Windows local):
  python run_lof_cic2017_raw.py ^
    --data_dir "C:\\Users\\Admin\\Desktop\\CIC_IDS_2017_LOF\\archive (1)" ^
    --pattern "*.csv" --prefix cic2017_raw --neighbors 20 --contam auto

Example (Server):
  python run_lof_cic2017_raw.py \
    --data_dir /home/bhoomika/ids/CICIDS2017 \
    --pattern "*.csv" --prefix cic2017_raw --neighbors 20 --contam auto
"""

import argparse, sys, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
)
from sklearn.utils import resample

# ---------- tiny helpers (minimal handling only) ----------
def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = pd.Series(df.columns).str.replace(r"\s+"," ", regex=True).str.strip()
    return df

def detect_label_column(df: pd.DataFrame, user_col: str | None):
    if user_col:
        if user_col in df.columns:
            return user_col
        low = [c.lower() for c in df.columns]
        if user_col.lower() in low:
            return df.columns[low.index(user_col.lower())]
        raise ValueError(f"--label '{user_col}' not found. Columns: {list(df.columns)[:10]} ...")
    low = [c.lower() for c in df.columns]
    for cand in ["label","labels","attack","attack category","attack_cat","class","target"]:
        if cand in low:
            return df.columns[low.index(cand)]
    for i,c in enumerate(low):
        if ("label" in c) or ("attack" in c):
            return df.columns[i]
    # heuristic: any object col with 'benign'/'normal'
    for c in df.columns:
        if df[c].dtype == "O":
            vals = set(str(v).strip().lower() for v in df[c].dropna().unique()[:200])
            if any(v in ("benign","normal","normal." ) for v in vals):
                return c
    raise ValueError("Could not detect label column; pass --label.")

def map_label_binary(s: pd.Series) -> np.ndarray:
    def m(v):
        t = str(v).strip().lower()
        return 0 if t in ("benign","normal","normal.") else 1
    return s.map(m).astype(int).values

def keep_numeric_drop_nonfinite(df: pd.DataFrame) -> np.ndarray:
    num = df.select_dtypes(include=[np.number]).copy()
    # Drop rows with any non-finite values (strict raw rule)
    mask = np.isfinite(num).all(axis=1)
    return num.loc[mask].values, mask

def save_cm_png(cm: np.ndarray, out: Path, title: str):
    fig = plt.figure(figsize=(6,5))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.xlabel("Predicted label"); plt.ylabel("True label")
    plt.xticks([0,1], ["Normal (0)","Anomaly (1)"])
    plt.yticks([0,1], ["Normal (0)","Anomaly (1)"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)

def lof_run(X: np.ndarray, y_true: np.ndarray, neighbors: int, contamination):
    # scale is essential for LOF
    Xs = StandardScaler().fit_transform(X)
    lof = LocalOutlierFactor(
        n_neighbors=neighbors,
        contamination=contamination,
        novelty=False,
        algorithm="auto",
        metric="euclidean",
        n_jobs=-1
    )
    y_hat_lof = lof.fit_predict(Xs)            # 1=inlier, -1=outlier
    scores = -lof.negative_outlier_factor_     # higher = more anomalous
    y_pred = np.where(y_hat_lof == -1, 1, 0).astype(int)
    return y_pred, scores

# ------------------------------ main ------------------------------
def main(argv=None):
    p = argparse.ArgumentParser("LOF over CIC-IDS-2017 (raw, minimal handling)")
    p.add_argument("--data_dir", required=True, help="Directory containing CIC-IDS-2017 CSVs")
    p.add_argument("--pattern", default="*.csv", help="Glob pattern, e.g. *.csv")
    p.add_argument("--label", default=None, help="Explicit label column name (optional)")
    p.add_argument("--neighbors", type=int, default=20, help="LOF n_neighbors (default 20)")
    p.add_argument("--contam", default="auto", help="LOF contamination: 'auto' or float (e.g. 0.05)")
    p.add_argument("--prefix", default="cic2017_raw", help="Output filename prefix")
    p.add_argument("--max_rows_per_file", type=int, default=120_000,
                   help="Stratified cap per file (LOF is O(n^2)); use --no_cap to disable.")
    p.add_argument("--no_cap", action="store_true", help="Disable per-file row cap (only if you have lots of RAM).")
    args = p.parse_args(argv)

    data_dir = Path(args.data_dir)
    assert data_dir.exists(), f"Data directory not found: {data_dir}"
    files = sorted([Path(x) for x in glob.glob(str(data_dir / args.pattern))])
    assert files, f"No files found matching: {data_dir}/{args.pattern}"

    # overall aggregation
    overall_true = []
    overall_pred = []

    rows = []
    print(f"[INFO] Found {len(files)} CSV files.")
    for fp in files:
        tag = fp.stem
        print(f"\n[FILE] {fp.name}")

        # 1) read raw CSV (BOM-safe), trim headers
        df = pd.read_csv(fp, low_memory=False, encoding="utf-8-sig")
        df = normalize_headers(df)
        print("[INFO] First columns:", list(df.columns)[:20])

        # 2) labels (binary: 0=Benign/Normal, 1=Attack)
        lbl_col = detect_label_column(df, args.label)
        y_all = map_label_binary(df[lbl_col])

        # 3) numeric matrix (raw), drop any non-finite rows (strict)
        X_all, finite_mask = keep_numeric_drop_nonfinite(df)
        y_all = y_all[finite_mask]

        if X_all.shape[0] == 0 or X_all.shape[1] == 0:
            print("[WARN] No usable rows or numeric features after finite filtering; skipping file.")
            continue

        print(f"[INFO] Raw numeric features: {X_all.shape[1]} | Rows after finite-filter: {X_all.shape[0]}")

        # 4) optional stratified cap (keeps class ratio)
        if (not args.no_cap) and X_all.shape[0] > args.max_rows_per_file:
            print(f"[WARN] Rows {X_all.shape[0]:,} > cap {args.max_rows_per_file:,}; stratified downsample for LOF.")
            df_tmp = pd.DataFrame(X_all)
            df_tmp["__y__"] = y_all
            maj = df_tmp[df_tmp["__y__"] == 0]
            minr = df_tmp[df_tmp["__y__"] == 1]
            if len(minr) > 0:
                maj_frac = len(maj) / len(df_tmp)
                maj_n = int(args.max_rows_per_file * maj_frac)
                min_n = args.max_rows_per_file - maj_n
                maj_s = resample(maj, replace=False, n_samples=min(min_n + maj_n - min_n, len(maj)), random_state=42)
                min_s = resample(minr, replace=False, n_samples=min(min_n, len(minr)), random_state=42)
                Xs = pd.concat([maj_s, min_s], axis=0).sample(frac=1.0, random_state=42).to_numpy()
                y_all = Xs[:, -1].astype(int)
                X_all = Xs[:, :-1]
                print(f"[OK] Downsampled to {X_all.shape[0]:,} rows (anomaly ratio ~ {y_all.mean():.4f})")
            else:
                print("[INFO] No anomalies; skipping cap.")

        # 5) LOF
        contamination = args.contam
        if contamination != "auto":
            try:
                contamination = float(contamination)
            except:
                print("[WARN] Invalid --contam; using 'auto'.")
                contamination = "auto"

        y_pred, scores = lof_run(X_all, y_all, neighbors=args.neighbors, contamination=contamination)

        # 6) metrics
        acc  = accuracy_score(y_all, y_pred)
        prec = precision_score(y_all, y_pred, zero_division=0, pos_label=1)
        rec  = recall_score(y_all, y_pred, zero_division=0, pos_label=1)
        f1   = f1_score(y_all, y_pred, zero_division=0, pos_label=1)
        cm   = confusion_matrix(y_all, y_pred, labels=[0,1])

        # save per-file artifacts
        pd.DataFrame({
            "Metric": ["Accuracy","Precision (pos=1)","Recall (pos=1)","F1-score (pos=1)"],
            "Value":  [acc, prec, rec, f1]
        }).to_csv(f"{args.prefix}_{tag}_metrics.csv", index=False)

        cm_df = pd.DataFrame(cm, index=["True 0 (Normal)","True 1 (Anomaly)"],
                                columns=["Pred 0 (Normal)","Pred 1 (Anomaly)"])
        cm_df.to_csv(f"{args.prefix}_{tag}_confusion_matrix.csv", index=True)
        save_cm_png(cm, Path(f"{args.prefix}_{tag}_confusion_matrix.png"), f"LOF Confusion: {tag}")

        pd.DataFrame(classification_report(y_all, y_pred, zero_division=0, output_dict=True))\
            .to_csv(f"{args.prefix}_{tag}_classification_report.csv")

        # curves (if both classes present)
        if len(np.unique(y_all)) == 2:
            try:
                rocauc = roc_auc_score(y_all, scores)
                ap = average_precision_score(y_all, scores)

                fpr, tpr, _ = roc_curve(y_all, scores)
                plt.figure(figsize=(6,5))
                plt.plot(fpr, tpr, linewidth=2); plt.plot([0,1],[0,1], linestyle="--")
                plt.title(f"ROC Curve ({tag}) | AUC={rocauc:.4f}")
                plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
                plt.tight_layout(); plt.savefig(f"{args.prefix}_{tag}_ROC_curve.png", dpi=300, bbox_inches="tight"); plt.close()

                pr, rc, _ = precision_recall_curve(y_all, scores)
                plt.figure(figsize=(6,5))
                plt.plot(rc, pr, linewidth=2)
                plt.title(f"Precision–Recall ({tag}) | AP={ap:.4f}")
                plt.xlabel("Recall"); plt.ylabel("Precision")
                plt.tight_layout(); plt.savefig(f"{args.prefix}_{tag}_PR_curve.png", dpi=300, bbox_inches="tight"); plt.close()
            except Exception:
                pass

        # accumulate for overall
        overall_true.append(y_all)
        overall_pred.append(y_pred)

        # to summary table
        rows.append({
            "file": fp.name,
            "rows_used": int(len(y_all)),
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1)
        })

    # overall aggregation
    if overall_true:
        Yt = np.concatenate(overall_true)
        Yp = np.concatenate(overall_pred)
        o_acc  = accuracy_score(Yt, Yp)
        o_prec = precision_score(Yt, Yp, zero_division=0, pos_label=1)
        o_rec  = recall_score(Yt, Yp, zero_division=0, pos_label=1)
        o_f1   = f1_score(Yt, Yp, zero_division=0, pos_label=1)
        o_cm   = confusion_matrix(Yt, Yp, labels=[0,1])

        # save overall
        pd.DataFrame({
            "Metric": ["Accuracy","Precision (pos=1)","Recall (pos=1)","F1-score (pos=1)"],
            "Value":  [o_acc, o_prec, o_rec, o_f1]
        }).to_csv(f"{args.prefix}_overall_metrics.csv", index=False)

        cm_df = pd.DataFrame(o_cm, index=["True 0 (Normal)","True 1 (Anomaly)"],
                                columns=["Pred 0 (Normal)","Pred 1 (Anomaly)"])
        cm_df.to_csv(f"{args.prefix}_overall_confusion.csv", index=True)
        save_cm_png(o_cm, Path(f"{args.prefix}_overall_confusion.png"), "LOF Confusion: OVERALL")

        pd.DataFrame(classification_report(Yt, Yp, zero_division=0, output_dict=True))\
            .to_csv(f"{args.prefix}_overall_classification_report.csv")

        rows.append({
            "file": "__OVERALL__",
            "rows_used": int(len(Yt)),
            "accuracy": float(o_acc),
            "precision": float(o_prec),
            "recall": float(o_rec),
            "f1": float(o_f1)
        })

    pd.DataFrame(rows).to_csv(f"{args.prefix}_batch_summary.csv", index=False)
    print(f"\n[OK] Wrote summary: {args.prefix}_batch_summary.csv")

if __name__ == "__main__":
    sys.exit(main())
