## 📘 Overview

This repository provides a **research-grade implementation** of **Local Outlier Factor (LOF)** for **unsupervised intrusion detection** on the [CIC-IDS-2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html).

The goal is to benchmark **density-based anomaly detection** on *raw, uncleaned* network traffic features — preserving natural data irregularities while ensuring computational stability.

The script automatically:
- Loads every `.csv` file in the dataset folder.
- Detects the label column and converts *Benign / Attack* to binary (0/1).
- Extracts numeric features only.
- Applies Z-score standardization.
- Runs **LOF** for each daily file and aggregates metrics across the full dataset.

The outputs include confusion matrices, ROC/PR curves, metrics tables, and summary CSVs — suitable for academic papers and reproducibility.

---

## ⚙️ Key Features

| Feature | Description |
|----------|-------------|
| **Minimal preprocessing** | Works directly on raw CSVs (no feature engineering). |
| **Automatic label detection** | Maps “Benign/Normal” → 0, others → 1. |
| **Scalable LOF** | Optional cap (default 120 k rows per file) for large datasets. |
| **Research-ready outputs** | Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices. |
| **Batch aggregation** | Combines per-day results into an overall summary. |

---

## 🧩 Repository Structure

.
├── run_lof_cic2017_raw.py # Main script
├── requirements.txt # Python dependencies
├── README.md # Project documentation (this file)
└── results/ # (optional) output folder for metrics & plots

---

## 🚀 Quick Start

### 1️⃣ Clone the repository

git clone https://github.com/<your-username>/LOF-CICIDS2017.git
cd LOF-CICIDS2017

### 2️⃣ Install dependencies

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

### 3️⃣ Run the experiment

# Example (Local)

python run_lof_cic2017_raw.py \
  --data_dir "C:\Users\Admin\OneDrive\Desktop\CIC_IDS_2017_LOF\archive_full" \
  --pattern "*.csv" \
  --prefix cic2017_raw \
  --neighbors 20 \
  --contam auto \
  --label Label

# Example (Server)

python run_lof_cic2017_raw.py \
  --data_dir /home/bhoomika/ids/archive_full \
  --pattern "*.csv" \
  --prefix cic2017_raw \
  --neighbors 20 \
  --contam auto \
  --label Label
