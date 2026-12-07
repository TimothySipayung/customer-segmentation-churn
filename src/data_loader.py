"""Data loading, validation, and order-level aggregation for Online Retail II."""

from pathlib import Path
import os
import pandas as pd

from src.config import DEFAULT_RAW_DATA_PATH, UCI_DATASET_URL


def resolve_data_path(data_path: str | Path | None = None) -> Path:
    """Resolve dataset path from argument, DATA_PATH env var, or default location."""
    if data_path is not None:
        return Path(data_path)
    env_path = os.getenv("DATA_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_RAW_DATA_PATH


def load_raw_retail_data(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load both sheets of the UCI Online Retail II Excel workbook (or CSV)."""
    path = resolve_data_path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            f"Please download 'online_retail_II.xlsx' from UCI ML Repository:\n"
            f"  {UCI_DATASET_URL}\n"
            f"and place it at '{DEFAULT_RAW_DATA_PATH}' (or pass --data <path>)."
        )

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    sheet_2009_2010 = pd.read_excel(path, sheet_name="Year 2009-2010")
    sheet_2010_2011 = pd.read_excel(path, sheet_name="Year 2010-2011")
    return pd.concat([sheet_2009_2010, sheet_2010_2011], ignore_index=True)


def clean_transactions(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Remove cancellations, guest rows, invalid prices/quantities, and duplicates."""
    df = raw_df.copy()

    # Exclude cancelled/returned invoices (prefixed with 'C')
    is_cancel = df["Invoice"].astype(str).str.startswith("C")
    df = df[~is_cancel].copy()

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate", "Customer ID"]).copy()
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    df = df.drop_duplicates().copy()

    df["Customer ID"] = df["Customer ID"].astype(int)
    df["line_value"] = df["Quantity"] * df["Price"]
    return df


def aggregate_to_orders(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate line-item transactions to order (invoice) level."""
    orders = (
        clean_df.groupby(["Invoice", "Customer ID"], as_index=False)
        .agg(
            InvoiceDate=("InvoiceDate", "min"),
            payment_value=("line_value", "sum"),
            Country=("Country", "first"),
        )
    )
    return orders
