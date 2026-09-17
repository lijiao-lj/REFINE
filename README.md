# REFINE

**REFINE: REFERENCE-INVARIANT RELATIONAL LEARNING FOR MULTIVARIATE TIME-SERIES ANOMALY DETECTION**

## Benchmarks

REFINE supports four public multivariate time-series anomaly detection benchmarks:

* **MSL** — Mars Science Laboratory
* **SMAP** — Soil Moisture Active Passive
* **SMD** — Server Machine Dataset
* **PSM** — Pooled Server Metrics

REFINE achieves strong VUS-ROC performance, including **0.903 on SMD** and **0.705 on PSM**.

## Repository Structure

```text
REFINE/
├── configs/                  # Experiment configurations
├── loaders/                  # Dataset loading and preprocessing
│   └── utils/                # Training, evaluation and scoring utilities
├── models/                   # Model components
├── tools/                    # Validation and diagnostic scripts
├── main.py                   # Main training/evaluation entry
├── utils.py
└── README.md
```

## Requirements

Recommended environment:

```text
Python >= 3.9
PyTorch
NumPy
Pandas
scikit-learn
```

Install the main dependencies with:

```bash
pip install torch numpy pandas scikit-learn
```

## Data Preparation

By default, datasets are expected under `./dataset`.

```text
dataset/
├── NASA/
│   ├── train/
│   ├── test/
│   └── labeled_anomalies.csv
├── ServerMachineDataset/
│   ├── train/
│   ├── test/
│   └── test_label/
└── PSM/
    ├── train.csv
    ├── test.csv
    └── test_label.csv
```

You can specify another location with:

```bash
--dataset-root /path/to/dataset
```

## Quick Start

Clone the repository:

```bash
git clone https://github.com/lijiao-lj/REFINE.git
cd REFINE
```

### Train and evaluate

Run REFINE on all four datasets:

```bash
python main.py \
  --datasets msl,smap,smd,psm \
  --dataset-root ./dataset \
  --output-dir ./runs/refine \
  --seed 0 \
  --gpu 0
```

Run on a single dataset:

```bash
python main.py \
  --datasets smd \
  --dataset-root ./dataset \
  --output-dir ./runs/smd \
  --seed 0
```

## Evaluation

Evaluate an existing checkpoint without retraining:

```bash
python main.py \
  --datasets smd \
  --dataset-root ./dataset \
  --checkpoint /path/to/checkpoint.pt \
  --test-only
```

The evaluation reports metrics including:

* ROC-AUC
* PR-AUC
* VUS-ROC
* VUS-PR

