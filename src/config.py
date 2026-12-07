"""Centralized configuration for Customer Segmentation & Churn Prediction."""

from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

DEFAULT_RAW_DATA_PATH = DATA_RAW_DIR / "online_retail_II.xlsx"
UCI_DATASET_URL = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"

# Time-based split (prevents temporal data leakage)
# Dataset spans 2009-12-01 to 2011-12-09 (~2 years).
# Observation window ends 180+ days before dataset end so label window is uncut.
CHURN_WINDOW_DAYS = 180
OBS_START = pd.Timestamp("2009-12-01")
OBS_END = pd.Timestamp("2011-06-08")
LABEL_START = OBS_END + pd.Timedelta(days=1)
LABEL_END = OBS_END + pd.Timedelta(days=CHURN_WINDOW_DAYS)

# Feature definitions
RFMT_FEATURES = ["Recency", "Frequency", "Monetary", "Tenure"]
MODEL_FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "Tenure",
    "Avg_Order_Value",
    "Avg_Purchase_Interval",
]
TARGET_COL = "Churn"

# Modeling & clustering defaults
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
DEFAULT_N_CLUSTERS = 4
WINDOW_SENSITIVITY_DAYS = [30, 60, 90, 180]
