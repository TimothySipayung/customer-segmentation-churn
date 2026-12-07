# Customer Segmentation (RFMT) & Churn Prediction

End-to-end retail customer analytics project combining **RFMT Customer Segmentation (K-Means)** and **Non-Contractual Churn Prediction** on the [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset (`2009–2011`, **1.06M** raw line items → **36,969** valid orders across **5,878** unique customers).

This project answers two core retention questions:
1. **Who are our customers?** Segmenting **4,960** observation-cohort buyers into actionable cohorts using Recency, Frequency, Monetary, and Tenure (RFMT).
2. **Who is likely to churn next — and how much revenue is at risk?** Predicting 180-day customer churn (`48.67%` churn rate) without temporal data leakage, explaining key drivers via **SHAP**, and quantifying targeted retention ROI.

---

## Key Results (UCI Online Retail II)

### 1. Customer Segments & Out-of-Fold Churn Risk
Applying `np.log1p` + `StandardScaler` before K-Means (`K=4`) prevents extreme B2B/wholesaler outliers from collapsing a cluster centroid and surfaces four distinct, well-calibrated customer cohorts:

| Segment | Customers | Share | Avg Recency | Avg Freq | Avg Monetary | Avg Tenure | Revenue Share | Actual Churn | OOF Pred Churn | Revenue at Risk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Champions** | 861 | 17.4% | 26.1 d | 16.9 | £9,274 | 471 d | **66.8%** | 9.4% | 10.0% | £608,557 |
| **At-Risk Regulars** | 1,664 | 33.6% | 146.0 d | 4.8 | £1,801 | 425 d | **25.1%** | 40.9% | 40.8% | **£1,159,067** |
| **New / Promising** | 550 | 11.1% | 50.1 d | 1.6 | £514 | 73 d | 2.4% | 46.6% | 47.0% | £98,268 |
| **Hibernating** | 1,885 | 38.0% | 297.5 d | 1.5 | £362 | 344 d | 5.7% | 74.1% | 73.6% | £473,733 |

> **Key Business Insight:** Although *Hibernating* has the highest churn rate (74.1%), **At-Risk Regulars** represent the largest pool of **Revenue at Risk (£1.16M)** — making them the #1 priority for targeted win-back campaigns.

![Segment Risk & Revenue at Risk](reports/figures/05_segment_risk_revenue.png)

---

### 2. Churn Model Benchmark & Holdout Evaluation
All preprocessing (`SimpleImputer` + `StandardScaler` for linear models) runs strictly inside `sklearn.pipeline.Pipeline` to guarantee zero leakage across 5-fold Stratified CV:

| Model | CV Accuracy | CV F1 | CV ROC-AUC | CV PR-AUC (AP) |
| :--- | ---: | ---: | ---: | ---: |
| Naive Baseline (Majority) | 0.5134 | 0.0000 | 0.5000 | 0.4866 |
| HistGradientBoosting (default) | 0.7044 | 0.7055 | 0.7872 | 0.7523 |
| Random Forest | 0.7102 | 0.7114 | 0.7943 | 0.7559 |
| Logistic Regression | 0.7193 | 0.7189 | 0.7966 | 0.7648 |
| **HistGradientBoosting (Tuned)** | — | — | — | **0.7729** |

**Holdout Test Set (Tuned HistGradientBoosting, `n = 992`):**
- **Accuracy:** `0.7308` | **Precision:** `0.7298` | **Recall:** `0.7101` | **F1:** `0.7198`
- **ROC-AUC:** `0.8166` | **PR-AUC (AP):** `0.7747` (+0.288 over naive baseline)

![Model Evaluation](reports/figures/03_model_evaluation.png)

### 3. Model Explainability (SHAP)
![SHAP Summary](reports/figures/04_shap_summary.png)

### 4. Business Impact Simulation (Top 20% Revenue-at-Risk)
Targeting the top **20%** customers ranked by `Monetary × OOF Churn Probability` (**992 customers**):
- **Targeted Revenue at Risk:** `£1,321,406`
- **Assumed Retention Lift:** `15%` → **Expected Saved Revenue:** `£198,211`
- **Campaign Cost** (`£15` / customer): `£14,880`
- **Estimated Net Benefit:** **`£183,331`** (~**1,232% ROI**)

---

## Engineering Decisions

| Area | Design Choice | Why It Matters |
| :--- | :--- | :--- |
| **Temporal Framing** | Disjoint Observation (`2009-12-01` to `2011-06-08`) vs. 180-day Label Window (`2011-06-09` to `2011-12-05`) | Prevents temporal data leakage common in naive RFM churn labels. |
| **Skewness-Aware Clustering** | `np.log1p` + `StandardScaler` prior to K-Means | Prevents extreme B2B/wholesaler outliers from collapsing a cluster centroid into <1% of customers. |
| **Leak-Free ML Pipelines** | `SimpleImputer` (median) & `StandardScaler` inside `Pipeline` | Guarantees zero train/validation leakage across CV folds; omits unnecessary scaling for tree models. |
| **Unbiased Risk Scoring** | 5-Fold **Out-of-Fold (`cross_val_predict`)** probabilities | Eliminates train-set overfitting bias; OOF churn rates match actual churn within ±0.6% per segment. |
| **Window Sensitivity** | Evaluated 30 / 60 / 90 / 180-day label windows | Confirms 180 days yields the strongest PR-AUC lift over naive baseline (`+0.282`). |

---

## Repository Structure

```text
.
├── data/
│   ├── raw/                     # Place `online_retail_II.xlsx` here (gitignored)
│   └── processed/               # Generated customer segment & OOF churn score tables
├── notebooks/
│   └── 01_customer_segmentation_and_churn.ipynb   # Full visual walkthrough & analysis
├── reports/
│   └── figures/                 # Exported high-res charts embedded in this README
├── src/
│   ├── config.py                # Centralized date windows, feature lists, constants
│   ├── data_loader.py           # Loading, cancellation/guest filtering, order aggregation
│   ├── features.py              # Disjoint temporal split & RFMT + behavioral features
│   ├── segmentation.py          # log1p K-Means, K evaluation, segment naming & strategies
│   ├── modeling.py              # Multi-model CV benchmark, tuning, OOF scoring, ROI sim
│   └── run_pipeline.py          # End-to-end CLI entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/TimothySipayung/customer-segmentation-churn.git
cd customer-segmentation-churn
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Dataset
Download **Online Retail II** (`online_retail_II.xlsx`) from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place it at:
```text
data/raw/online_retail_II.xlsx
```

### 3. Run End-to-End Pipeline (CLI)
```bash
python -m src.run_pipeline
```
Outputs the scored customer table (segments, out-of-fold churn probabilities, and Revenue-at-Risk) to `data/processed/customer_segments_and_churn_scores.csv`.

### 4. Run the Interactive Analysis Notebook
```bash
jupyter notebook notebooks/01_customer_segmentation_and_churn.ipynb
```

---

## Business Action Framework

| Segment | Profile | Retention Strategy |
| :--- | :--- | :--- |
| **Champions** | Lowest Recency (26d), highest Frequency & Monetary (66.8% revenue) | VIP loyalty perks, early access, priority support, referral incentives |
| **At-Risk Regulars** | Established buyers (425d tenure) with widening Recency (146d); **£1.16M at risk** | High-priority win-back vouchers, personalized reminders, targeted cross-sell |
| **New / Promising** | Recently acquired (73d tenure, 1–2 orders); 46.6% churn risk | Onboarding welcome journey, 2nd/3rd-order incentives within 30–60 days |
| **Hibernating** | Long inactive (298d recency), lowest spend, 74.1% churn | Low-cost automated re-engagement; avoid heavy discounting |
