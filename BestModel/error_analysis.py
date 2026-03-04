"""
Error Analysis for Exercise 5.2

Analyses dev set predictions vs gold labels.
Produces error analysis figures and statistics.

Usage:
    python error_analysis.py \
        --data_dir ./data \
        --pred_file ./output/final/dev.txt \
        --output_dir ./error_analysis
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, classification_report


def load_data(data_dir):
    rows = []
    with open(os.path.join(data_dir, "dontpatronizeme_pcl.tsv"), encoding="utf-8") as f:
        for line in f.readlines()[4:]:
            parts = line.strip().split("\t")
            if len(parts) >= 6:
                rows.append({
                    "par_id": int(parts[0]),
                    "keyword": parts[2],
                    "country": parts[3],
                    "text": parts[4],
                    "orig_label": int(parts[5]),
                    "label": 0 if int(parts[5]) <= 1 else 1,
                })
    df = pd.DataFrame(rows)
    dev_ids = set(pd.read_csv(os.path.join(data_dir, "dev_semeval_parids-labels.csv"))["par_id"])
    dev_df = df[df["par_id"].isin(dev_ids)].reset_index(drop=True)
    return dev_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--pred_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./error_analysis")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dev_df = load_data(args.data_dir)
    preds = np.loadtxt(args.pred_file, dtype=int)
    dev_df["pred"] = preds
    dev_df["text_length"] = dev_df["text"].str.split().str.len()

    gold = dev_df["label"].values
    print(f"=== Overall Results ===")
    print(classification_report(gold, preds, target_names=["No PCL", "PCL"]))

    # Error types
    dev_df["error_type"] = "TN"
    dev_df.loc[(gold == 1) & (preds == 1), "error_type"] = "TP"
    dev_df.loc[(gold == 1) & (preds == 0), "error_type"] = "FN"
    dev_df.loc[(gold == 0) & (preds == 1), "error_type"] = "FP"

    tp = (dev_df["error_type"] == "TP").sum()
    fp = (dev_df["error_type"] == "FP").sum()
    fn = (dev_df["error_type"] == "FN").sum()
    tn = (dev_df["error_type"] == "TN").sum()
    print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")


    # Analysis 1: Confusion matrix

    cm = confusion_matrix(gold, preds)
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No PCL", "PCL"])
    ax.set_yticklabels(["No PCL", "PCL"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


    # Analysis 2: F1 by keyword

    keyword_results = []
    for kw in sorted(dev_df["keyword"].unique()):
        mask = dev_df["keyword"] == kw
        sub = dev_df[mask]
        n_pos = (sub["label"] == 1).sum()
        n_total = len(sub)
        if n_pos > 0:
            f1 = f1_score(sub["label"], sub["pred"])
            tp_kw = ((sub["label"] == 1) & (sub["pred"] == 1)).sum()
            fn_kw = ((sub["label"] == 1) & (sub["pred"] == 0)).sum()
            fp_kw = ((sub["label"] == 0) & (sub["pred"] == 1)).sum()
        else:
            f1 = None
            tp_kw, fn_kw, fp_kw = 0, 0, 0
        keyword_results.append({
            "keyword": kw, "n_total": n_total, "n_pos": n_pos,
            "f1": f1, "tp": tp_kw, "fn": fn_kw, "fp": fp_kw
        })
    kw_df = pd.DataFrame(keyword_results).sort_values("f1", ascending=True, na_position="first")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # F1 by keyword
    valid_kw = kw_df[kw_df["f1"].notna()]
    colors = ["#d32f2f" if f1 < 0.5 else "#ff9800" if f1 < 0.6 else "#4caf50" for f1 in valid_kw["f1"]]
    axes[0].barh(valid_kw["keyword"], valid_kw["f1"], color=colors)
    axes[0].set_xlabel("F1 Score (Positive Class)")
    axes[0].set_title("F1 by Keyword")
    axes[0].axvline(x=0.6445, color="blue", linestyle="--", alpha=0.7, label="Overall F1")
    axes[0].legend()
    axes[0].set_xlim(0, 1)

    # Error counts by keyword
    axes[1].barh(valid_kw["keyword"], valid_kw["fn"], color="#d32f2f", label="False Neg", alpha=0.8)
    axes[1].barh(valid_kw["keyword"], valid_kw["fp"], left=valid_kw["fn"].values,
                 color="#ff9800", label="False Pos", alpha=0.8)
    axes[1].set_xlabel("Count")
    axes[1].set_title("Error Counts by Keyword")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "f1_by_keyword.png"), dpi=150)
    plt.close()

    print("\n=== F1 by Keyword ===")
    for _, row in kw_df.iterrows():
        f1_str = f"{row['f1']:.4f}" if row['f1'] is not None else "N/A"
        print(f"  {row['keyword']:15s}: F1={f1_str} (TP={row['tp']}, FN={row['fn']}, FP={row['fp']}, total={row['n_total']}, pos={row['n_pos']})")


    # Analysis 3: Errors by original label (borderline analysis)

    label_analysis = []
    for orig_label in sorted(dev_df["orig_label"].unique()):
        mask = dev_df["orig_label"] == orig_label
        sub = dev_df[mask]
        binary_label = 0 if orig_label <= 1 else 1
        if binary_label == 1:
            # Recall for this severity level
            correct = (sub["pred"] == 1).sum()
            total = len(sub)
            recall = correct / total if total > 0 else 0
            label_analysis.append({"orig_label": orig_label, "n": total,
                                   "correct": correct, "recall": recall})
        else:
            # Specificity for negatives
            correct = (sub["pred"] == 0).sum()
            total = len(sub)
            spec = correct / total if total > 0 else 0
            label_analysis.append({"orig_label": orig_label, "n": total,
                                   "correct": correct, "accuracy": spec})

    print("\n=== Performance by Original Label ===")
    for la in label_analysis:
        metric = la.get("recall", la.get("accuracy", 0))
        metric_name = "Recall" if la["orig_label"] >= 2 else "Specificity"
        print(f"  Label {la['orig_label']}: {metric_name}={metric:.4f} ({la['correct']}/{la['n']})")

    fig, ax = plt.subplots(figsize=(8, 5))
    labels_sorted = sorted(dev_df["orig_label"].unique())
    recall_by_label = []
    for ol in labels_sorted:
        sub = dev_df[dev_df["orig_label"] == ol]
        binary = 0 if ol <= 1 else 1
        if binary == 1:
            recall_by_label.append((sub["pred"] == 1).sum() / len(sub))
        else:
            recall_by_label.append((sub["pred"] == 0).sum() / len(sub))

    colors_label = ["#4caf50", "#4caf50", "#ff9800", "#2196f3", "#2196f3"]
    bar_labels = ["Spec (neg)", "Spec (neg)", "Recall (borderline)", "Recall (mod PCL)", "Recall (strong PCL)"]
    bars = ax.bar(labels_sorted, recall_by_label, color=colors_label, edgecolor="black", alpha=0.8)
    ax.set_xlabel("Original Annotation Label (0-4)")
    ax.set_ylabel("Correct Classification Rate")
    ax.set_title("Model Performance by Annotation Severity")
    ax.set_xticks(labels_sorted)
    ax.set_xticklabels([f"Label {l}\n(n={len(dev_df[dev_df['orig_label']==l])})" for l in labels_sorted])
    ax.axvline(x=1.5, color="red", linestyle="--", alpha=0.5, label="Binary threshold")
    ax.legend()
    ax.set_ylim(0, 1.05)
    for bar, val in zip(bars, recall_by_label):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "performance_by_severity.png"), dpi=150)
    plt.close()


    # Analysis 4: Text length vs error type

    fig, ax = plt.subplots(figsize=(8, 5))
    for etype, color, label in [("TP", "#4caf50", "True Pos"), ("FP", "#ff9800", "False Pos"),
                                 ("FN", "#d32f2f", "False Neg"), ("TN", "#90caf9", "True Neg")]:
        sub = dev_df[dev_df["error_type"] == etype]
        if len(sub) > 0:
            ax.hist(sub["text_length"], bins=30, alpha=0.5, label=f"{label} (n={len(sub)})",
                    color=color, density=True)
    ax.set_xlabel("Text Length (words)")
    ax.set_ylabel("Density")
    ax.set_title("Text Length Distribution by Prediction Outcome")
    ax.legend()
    ax.set_xlim(0, 200)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "length_vs_errors.png"), dpi=150)
    plt.close()


    # Save example errors for qualitative analysis

    print("\n=== Example False Negatives (missed PCL) ===")
    fn_examples = dev_df[dev_df["error_type"] == "FN"].sample(min(10, fn), random_state=42)
    for _, row in fn_examples.iterrows():
        print(f"  [label={row['orig_label']}, kw={row['keyword']}] {row['text'][:150]}...")

    print("\n=== Example False Positives (wrongly predicted PCL) ===")
    fp_examples = dev_df[dev_df["error_type"] == "FP"].sample(min(10, fp), random_state=42)
    for _, row in fp_examples.iterrows():
        print(f"  [label={row['orig_label']}, kw={row['keyword']}] {row['text'][:150]}...")

    # Save error examples to file
    fn_examples.to_csv(os.path.join(args.output_dir, "false_negatives.csv"), index=False)
    fp_examples.to_csv(os.path.join(args.output_dir, "false_positives.csv"), index=False)

    # Save summary stats
    summary = {
        "total_dev": len(dev_df),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "f1": f1_score(gold, preds),
        "keyword_f1": {row["keyword"]: row["f1"] for _, row in kw_df.iterrows() if row["f1"] is not None},
    }
    import json
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nFigures saved to {args.output_dir}/")
    print("Done!")


if __name__ == "__main__":
    main()