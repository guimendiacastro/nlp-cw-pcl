
# PCL Detection — SemEval 2022 Task 4 (Subtask 1)

Fine-tuning RoBERTa-large for Patronising and Condescending Language detection (SemEval 2022 Task 4, Subtask 1): focal loss, weighted sampling, and multi-seed ensembling.

**Dev set F1: 0.6445** (+15.45 points over the RoBERTa-base baseline of 0.49)

---

## Repository Structure

```
.
├── BestModel/
│   ├── train.py              # Main training script (BestModel)
│   ├── error_analysis.py     # Error analysis script (Exercise 5.2)
│   └── requirements.txt      # Python dependencies
├── ensemble_output/
│   └── final/
│       ├── dev.txt           # Dev set predictions (Exercise 5.1)
│       └── test.txt          # Test set predictions (Exercise 5.1)
├── error_analysis/
│   ├── confusion_matrix.png
│   ├── f1_by_keyword.png
│   ├── performance_by_severity.png
│   ├── length_vs_errors.png
│   ├── false_negatives.csv
│   ├── false_positives.csv
│   └── summary.json
├── submit_job.sh             # SLURM job submission script
└── README.md
```

---

## Data

Download from the official SemEval 2022 Task 4 repository and place files in `data/`:

- `dontpatronizeme_pcl.tsv`
- `train_semeval_parids-labels.csv`
- `dev_semeval_parids-labels.csv`
- `task4_test.tsv`

All four files are available from the [task repository](https://github.com/Perez-Almendros/SemEval2022-Task4-PatronizingAndCondescendingLanguageDetection).

---

## Approach (BestModel)

Four contributions on top of RoBERTa-large:

1. **Keyword-aware input formatting**: prepends the vulnerable community keyword to each paragraph: `Community: homeless. <paragraph>`
2. **Focal Loss**: α=0.75, γ=2.0; down-weights easy negatives to focus on hard borderline cases
3. **Weighted Random Sampling**: oversamples the minority class using weights ∝ 1/√n_c
4. **Multi-seed ensemble with F1-optimised threshold**: trains 3 seeds (42, 123, 456), averages probabilities, and sweeps thresholds to maximise positive-class F1

---

## Results

| Model | F1 (Dev) |
|---|---|
| RoBERTa-base baseline | 0.4900 |
| RoBERTa-large + ours (seed 42) | 0.6408 |
| RoBERTa-large + ours (seed 123) | 0.5983 |
| RoBERTa-large + ours (seed 456) | 0.6224 |
| **Ensemble (avg probs, t=0.33)** | **0.6445** |

Predictions are in `ensemble_output/final/dev.txt` and `ensemble_output/final/test.txt`.

---

## Setup

```bash
pip install -r BestModel/requirements.txt
```

---

## Training

```bash
# Single model
python BestModel/train.py \
    --data_dir ./data \
    --output_dir ./output

# Ensemble (3 seeds, then majority vote)
python BestModel/train.py \
    --data_dir ./data \
    --output_dir ./ensemble_output \
    --ensemble
```

Key hyperparameters:

| Parameter | Value |
|---|---|
| Model | roberta-large |
| Max length | 256 |
| Batch size | 8 |
| Learning rate | 1e-5 |
| Epochs | 7 (early stopping, patience=3) |
| Focal α | 0.75 |
| Focal γ | 2.0 |
| Warmup ratio | 0.1 |
| Weight decay | 0.01 |
| Seeds | 42, 123, 456 |

---

## Error Analysis

```bash
python BestModel/error_analysis.py \
    --data_dir ./data \
    --pred_file ./ensemble_output/final/dev.txt \
    --output_dir ./error_analysis
```

Outputs confusion matrix, per-keyword F1, performance by annotation severity, and text length distributions. Example false negatives and false positives are saved to CSV.
