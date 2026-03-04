"""
PCL Detection: BestModel Training Script

Fine-tunes RoBERTa-large for Patronising and Condescending Language detection.

Novel contributions beyond the pre-trained model:
1. Keyword-aware input formatting (prepends vulnerable community keyword)
2. Weighted Random Sampling + Focal Loss (handles 9.5:1 class imbalance)
3. F1-optimised classification threshold (post-hoc tuning)
4. Multi-seed ensemble with majority voting

Usage:
    # Single model
    python train.py --data_dir ./data --output_dir ./output

    # Ensemble (trains 3 seeds, then majority votes)
    python train.py --data_dir ./data --output_dir ./output --ensemble
"""

import os
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup,
)
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
import json
import warnings
warnings.filterwarnings("ignore")



# Configuration

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="./output")
    p.add_argument("--model_name", type=str, default="roberta-large")
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--focal_alpha", type=float, default=0.75)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--no_keyword", action="store_true", default=False)
    p.add_argument("--ensemble", action="store_true", default=False,
                   help="Train 3 seeds and majority vote")
    p.add_argument("--ensemble_seeds", type=int, nargs="+", default=[42, 123, 456])
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



# Data Loading

def load_pcl_data(data_dir):
    """Load dataset and split into train/dev using official split files."""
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
                    "label": 0 if int(parts[5]) <= 1 else 1,
                })
    df = pd.DataFrame(rows)

    train_ids = set(pd.read_csv(os.path.join(data_dir, "train_semeval_parids-labels.csv"))["par_id"])
    dev_ids = set(pd.read_csv(os.path.join(data_dir, "dev_semeval_parids-labels.csv"))["par_id"])

    train_df = df[df["par_id"].isin(train_ids)].reset_index(drop=True)
    dev_df = df[df["par_id"].isin(dev_ids)].reset_index(drop=True)
    print(f"Train: {len(train_df)} ({train_df['label'].sum()} pos)  Dev: {len(dev_df)} ({dev_df['label'].sum()} pos)")
    return train_df, dev_df


def load_test_data(data_dir):
    """Load official test set (no labels)."""
    rows = []
    with open(os.path.join(data_dir, "task4_test.tsv"), encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                rows.append({"par_id": parts[0], "keyword": parts[2], "country": parts[3], "text": parts[4]})
    return pd.DataFrame(rows)



# Dataset

class PCLDataset(Dataset):
    def __init__(self, texts, keywords, tokenizer, max_length, labels=None, use_keyword=True):
        self.texts = texts
        self.keywords = keywords
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labels = labels
        self.use_keyword = use_keyword

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        # CONTRIBUTION 1: Keyword-aware input formatting
        if self.use_keyword and self.keywords is not None:
            text = f"Community: {self.keywords[idx].replace('-', ' ')}. {text}"

        enc = self.tokenizer(text, max_length=self.max_length, padding="max_length",
                             truncation=True, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item



# Focal Loss (CONTRIBUTION 2a)

class FocalLoss(nn.Module):
    """Down-weights easy examples so the model focuses on hard borderline cases."""
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        loss = alpha_t * ((1 - pt) ** self.gamma) * (-torch.log(pt + 1e-8))
        return loss.mean()



# Training & Evaluation

def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device):
    model.train()
    total_loss, all_preds, all_labels = 0, [], []
    for batch in loader:
        labels = batch.pop("labels").to(device)
        inputs = {k: v.to(device) for k, v in batch.items()}
        logits = model(**inputs).logits
        loss = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
        all_preds.extend(logits.argmax(-1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / len(loader), f1_score(all_labels, all_preds)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, all_probs, all_labels = 0, [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            total_loss += loss_fn(logits, labels).item()
            all_probs.extend(torch.softmax(logits, -1)[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    probs, labels = np.array(all_probs), np.array(all_labels)
    preds = (probs >= 0.5).astype(int)
    return total_loss / len(loader), f1_score(labels, preds), probs, labels


def find_optimal_threshold(probs, labels):
    """CONTRIBUTION 3: Sweep thresholds to maximise positive-class F1."""
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.20, 0.65, 0.01):
        f1 = f1_score(labels, (probs >= t).astype(int))
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


def predict(model, loader, device, threshold=0.5):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            batch.pop("labels", None)
            inputs = {k: v.to(device) for k, v in batch.items()}
            probs = torch.softmax(model(**inputs).logits, -1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
    probs = np.array(all_probs)
    return (probs >= threshold).astype(int), probs



# Single Seed Training

def train_single(args, seed, train_df, dev_df, test_df, device):
    """Train one model with a given seed. Returns output directory path."""
    if args.ensemble:
        out_dir = os.path.join(args.output_dir, f"seed_{seed}")
    else:
        out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    set_seed(seed)
    use_keyword = not args.no_keyword

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_ds = PCLDataset(train_df["text"].values, train_df["keyword"].values,
                          tokenizer, args.max_length, train_df["label"].values, use_keyword)
    dev_ds = PCLDataset(dev_df["text"].values, dev_df["keyword"].values,
                        tokenizer, args.max_length, dev_df["label"].values, use_keyword)
    test_ds = PCLDataset(test_df["text"].values, test_df["keyword"].values,
                         tokenizer, args.max_length, use_keyword=use_keyword)

    # CONTRIBUTION 2b: Weighted Random Sampling
    labels = train_df["label"].values
    weights = (1.0 / np.sqrt(np.bincount(labels).astype(float)))[labels]
    sampler = WeightedRandomSampler(weights, len(labels), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, torch_dtype=torch.float32).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps)
    loss_fn = FocalLoss(args.focal_alpha, args.focal_gamma)

    # Training loop
    best_f1, patience_counter = 0, 0
    print(f"\n--- Seed {seed} ---")

    for epoch in range(args.epochs):
        tr_loss, tr_f1 = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
        dv_loss, dv_f1, dv_probs, dv_labels = evaluate(model, dev_loader, loss_fn, device)
        opt_t, opt_f1 = find_optimal_threshold(dv_probs, dv_labels)

        print(f"  Epoch {epoch+1}/{args.epochs} | "
              f"Train F1: {tr_f1:.4f} | Dev F1: {dv_f1:.4f} | "
              f"Opt Thresh: {opt_t:.2f} F1: {opt_f1:.4f}")

        if opt_f1 > best_f1:
            best_f1 = opt_f1
            patience_counter = 0
            model.save_pretrained(os.path.join(out_dir, "best_model"))
            tokenizer.save_pretrained(os.path.join(out_dir, "best_model"))
            json.dump({"threshold": opt_t, "dev_f1": opt_f1},
                      open(os.path.join(out_dir, "best_threshold.json"), "w"))
            print(f"    -> Saved (F1={opt_f1:.4f}, thresh={opt_t:.2f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"    Early stopping at epoch {epoch+1}")
                break

    # Load best and generate predictions
    model = AutoModelForSequenceClassification.from_pretrained(
        os.path.join(out_dir, "best_model"), torch_dtype=torch.float32).to(device)
    thresh = json.load(open(os.path.join(out_dir, "best_threshold.json")))["threshold"]

    dev_preds, dev_probs = predict(model, dev_loader, device, thresh)
    test_preds, test_probs = predict(model, test_loader, device, thresh)

    np.savetxt(os.path.join(out_dir, "dev.txt"), dev_preds, fmt="%d")
    np.savetxt(os.path.join(out_dir, "test.txt"), test_preds, fmt="%d")
    np.save(os.path.join(out_dir, "dev_probs.npy"), dev_probs)
    np.save(os.path.join(out_dir, "test_probs.npy"), test_probs)

    final_f1 = f1_score(dev_df["label"].values, dev_preds)
    print(f"  Seed {seed} final: F1={final_f1:.4f} (thresh={thresh:.2f})")

    json.dump({"seed": seed, "best_dev_f1": best_f1, "threshold": thresh,
               "final_dev_f1": final_f1, "model": args.model_name},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    del model
    torch.cuda.empty_cache()
    return out_dir



# Ensemble (CONTRIBUTION 4)

def run_ensemble(seed_dirs, dev_labels, output_dir):
    """Majority vote and probability averaging across seeds."""
    os.makedirs(output_dir, exist_ok=True)

    all_dev_preds, all_test_preds = [], []
    all_dev_probs, all_test_probs = [], []

    for d in seed_dirs:
        all_dev_preds.append(np.loadtxt(os.path.join(d, "dev.txt"), dtype=int))
        all_test_preds.append(np.loadtxt(os.path.join(d, "test.txt"), dtype=int))
        all_dev_probs.append(np.load(os.path.join(d, "dev_probs.npy")))
        all_test_probs.append(np.load(os.path.join(d, "test_probs.npy")))

    dev_preds_stack = np.stack(all_dev_preds)
    test_preds_stack = np.stack(all_test_preds)
    dev_probs_avg = np.mean(all_dev_probs, axis=0)
    test_probs_avg = np.mean(all_test_probs, axis=0)

    # Method 1: Majority vote
    dev_mv = (dev_preds_stack.mean(axis=0) >= 0.5).astype(int)
    test_mv = (test_preds_stack.mean(axis=0) >= 0.5).astype(int)
    mv_f1 = f1_score(dev_labels, dev_mv)

    # Method 2: Average probabilities + threshold tuning
    best_t, avg_f1 = find_optimal_threshold(dev_probs_avg, dev_labels)
    dev_avg = (dev_probs_avg >= best_t).astype(int)
    test_avg = (test_probs_avg >= best_t).astype(int)

    print(f"\n{'='*50}")
    print(f"Ensemble Results ({len(seed_dirs)} models)")
    print(f"{'='*50}")
    for d in seed_dirs:
        cfg = json.load(open(os.path.join(d, "config.json")))
        print(f"  Seed {cfg['seed']}: F1={cfg['final_dev_f1']:.4f}")
    print(f"\n  Majority vote:       F1={mv_f1:.4f}")
    print(f"  Avg probs (t={best_t:.2f}): F1={avg_f1:.4f}")

    # Use whichever is better
    if avg_f1 >= mv_f1:
        final_dev, final_test, method, final_f1 = dev_avg, test_avg, "avg_probs", avg_f1
    else:
        final_dev, final_test, method, final_f1 = dev_mv, test_mv, "majority_vote", mv_f1

    print(f"\n  -> Using {method} (F1={final_f1:.4f})")
    print(f"\n{classification_report(dev_labels, final_dev, target_names=['No PCL', 'PCL'])}")

    np.savetxt(os.path.join(output_dir, "dev.txt"), final_dev, fmt="%d")
    np.savetxt(os.path.join(output_dir, "test.txt"), final_test, fmt="%d")
    print(f"Saved: dev.txt ({final_dev.sum()} pos), test.txt ({final_test.sum()} pos)")

    json.dump({"method": method, "ensemble_f1": final_f1, "mv_f1": mv_f1,
               "avg_f1": avg_f1, "num_models": len(seed_dirs)},
              open(os.path.join(output_dir, "ensemble_config.json"), "w"), indent=2)



# Main

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_df, dev_df = load_pcl_data(args.data_dir)
    test_df = load_test_data(args.data_dir)

    print(f"\nModel: {args.model_name}")
    print(f"Keyword input: {not args.no_keyword}")
    print(f"Focal Loss: alpha={args.focal_alpha}, gamma={args.focal_gamma}")
    print(f"Ensemble: {args.ensemble}")

    if args.ensemble:
        seed_dirs = []
        for seed in args.ensemble_seeds:
            d = train_single(args, seed, train_df, dev_df, test_df, device)
            seed_dirs.append(d)
        run_ensemble(seed_dirs, dev_df["label"].values, os.path.join(args.output_dir, "final"))
    else:
        train_single(args, args.seed, train_df, dev_df, test_df, device)

    print("\nDone!")


if __name__ == "__main__":
    main()