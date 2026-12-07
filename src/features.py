"""Temporal splitting and leak-free RFMT + behavioral feature engineering."""

import numpy as np
import pandas as pd

from src.config import OBS_START, OBS_END, CHURN_WINDOW_DAYS, MODEL_FEATURES


def split_observation_and_label(
    orders_df: pd.DataFrame,
    obs_start: pd.Timestamp = OBS_START,
    obs_end: pd.Timestamp = OBS_END,
    churn_window_days: int = CHURN_WINDOW_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split orders into strictly disjoint observation and future label windows."""
    label_start = obs_end + pd.Timedelta(days=1)
    label_end = obs_end + pd.Timedelta(days=churn_window_days)

    df_obs = orders_df[
        (orders_df["InvoiceDate"] >= obs_start)
        & (orders_df["InvoiceDate"] <= obs_end)
    ].copy()

    df_label = orders_df[
        (orders_df["InvoiceDate"] >= label_start)
        & (orders_df["InvoiceDate"] <= label_end)
    ].copy()

    return df_obs, df_label


def _avg_purchase_interval(dates: pd.Series) -> float:
    if len(dates) < 2:
        return np.nan
    return float(dates.diff().dt.days.dropna().mean())


def build_rfmt_features(
    df_obs: pd.DataFrame,
    obs_end: pd.Timestamp = OBS_END,
) -> pd.DataFrame:
    """Build customer-level RFMT and behavioral features from observation window only."""
    ref_date = obs_end + pd.Timedelta(days=1)

    df_obs_sorted = df_obs.sort_values(["Customer ID", "InvoiceDate"])
    interval_df = (
        df_obs_sorted.groupby("Customer ID")["InvoiceDate"]
        .apply(_avg_purchase_interval)
        .reset_index()
        .rename(columns={"InvoiceDate": "Avg_Purchase_Interval"})
    )

    rfmt = (
        df_obs.groupby("Customer ID")
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            FirstPurchase=("InvoiceDate", "min"),
            Frequency=("Invoice", "nunique"),
            Monetary=("payment_value", "sum"),
        )
        .reset_index()
    )

    rfmt["Recency"] = (ref_date - rfmt["LastPurchase"]).dt.days
    rfmt["Tenure"] = (ref_date - rfmt["FirstPurchase"]).dt.days
    rfmt["Avg_Order_Value"] = rfmt["Monetary"] / rfmt["Frequency"]

    rfmt = rfmt.merge(interval_df, on="Customer ID", how="left")
    return rfmt[["Customer ID"] + MODEL_FEATURES].copy()


def attach_churn_label(
    rfmt_df: pd.DataFrame,
    df_label: pd.DataFrame,
) -> pd.DataFrame:
    """Label customers as churned (1) if they make zero purchases in the label window."""
    active_customers = set(df_label["Customer ID"].unique())
    labeled = rfmt_df.copy()
    labeled["Churn"] = (~labeled["Customer ID"].isin(active_customers)).astype(int)
    return labeled
