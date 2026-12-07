"""RFMT Customer Segmentation using log1p + StandardScaler K-Means."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_N_CLUSTERS, RANDOM_STATE, RFMT_FEATURES

SEGMENT_STRATEGIES = {
    "Champions": {
        "Karakteristik": (
            "Recency terendah (~26 hari) dengan Frequency, Monetary, dan Tenure tertinggi. "
            "Pelanggan inti yang menyumbang porsi revenue terbesar (~67%)."
        ),
        "Prioritas": "Retensi VIP & maksimalkan Customer Lifetime Value (CLV)",
        "Strategi": (
            "Program loyalitas VIP, early access produk baru, layanan prioritas, "
            "dan referral incentive."
        ),
    },
    "At-Risk Regulars": {
        "Karakteristik": (
            "Pelanggan lama dengan histori belanja menengah-tinggi (Frequency & Monetary solid), "
            "namun Recency mulai melebar (~146 hari) sehingga menyimpan Revenue-at-Risk terbesar."
        ),
        "Prioritas": "Prioritas utama reaktivasi untuk menyelamatkan revenue",
        "Strategi": (
            "Win-back campaign terpersonalisasi, voucher comeback berbatas waktu, "
            "dan penawaran cross-sell berbasis histori pembelian."
        ),
    },
    "New / Promising": {
        "Karakteristik": (
            "Pelanggan baru (Tenure paling singkat ~73 hari) dengan 1–2 transaksi awal "
            "dan Recency masih relatif baru (~50 hari)."
        ),
        "Prioritas": "Onboarding & mendorong repeat purchase ke-2 / ke-3",
        "Strategi": (
            "Welcome journey, edukasi katalog produk, rekomendasi personal, dan "
            "insentif pembelian ulang dalam 30–60 hari pertama."
        ),
    },
    "Hibernating": {
        "Karakteristik": (
            "Recency sangat tinggi (~298 hari tidak aktif) dengan Frequency & "
            "Monetary terendah serta probabilitas churn tertinggi (~74%)."
        ),
        "Prioritas": "Efisiensi biaya retensi (low-cost reactivation)",
        "Strategi": (
            "Automasi email/SMS re-engagement berbiaya rendah; hindari subsidi "
            "diskon besar kecuali untuk akun dengan nilai historis tinggi."
        ),
    },
}


def preprocess_rfmt_for_clustering(
    rfmt_df: pd.DataFrame,
    features: list[str] = RFMT_FEATURES,
    use_log1p: bool = True,
) -> tuple[np.ndarray, StandardScaler]:
    """Apply optional log1p transform (to curb extreme skewness) and StandardScaler."""
    X = rfmt_df[features].clip(lower=0).to_numpy(dtype=float)
    if use_log1p:
        X = np.log1p(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_range: range = range(2, 11),
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate K-Means across candidate K values with internal metrics and balance."""
    rows = []
    n_samples = len(X_scaled)
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        counts = pd.Series(labels).value_counts()
        rows.append(
            {
                "K": k,
                "Inertia": km.inertia_,
                "Silhouette": silhouette_score(
                    X_scaled,
                    labels,
                    sample_size=min(10000, n_samples),
                    random_state=random_state,
                ),
                "DBI": davies_bouldin_score(X_scaled, labels),
                "CHI": calinski_harabasz_score(X_scaled, labels),
                "Min_Cluster_Size": int(counts.min()),
                "Min_Cluster_Pct": round(float(counts.min() / n_samples * 100), 2),
            }
        )
    return pd.DataFrame(rows)


def assign_segment_names(cluster_profile: pd.DataFrame) -> dict[int, str]:
    """Map clusters to profile-consistent business segment names using RFMT dimensions."""
    n_clusters = len(cluster_profile)
    if n_clusters == 4:
        remaining = set(cluster_profile.index.tolist())
        mapping: dict[int, str] = {}

        # 1. Champions: highest Monetary & Frequency
        champ = int(cluster_profile.loc[list(remaining), "Monetary"].idxmax())
        mapping[champ] = "Champions"
        remaining.remove(champ)

        # 2. Hibernating: highest Recency (longest inactive)
        hib = int(cluster_profile.loc[list(remaining), "Recency"].idxmax())
        mapping[hib] = "Hibernating"
        remaining.remove(hib)

        # 3. New / Promising: lowest Tenure among remaining
        new_cust = int(cluster_profile.loc[list(remaining), "Tenure"].idxmin())
        mapping[new_cust] = "New / Promising"
        remaining.remove(new_cust)

        # 4. At-Risk Regulars: remaining established customers with mid-high spend
        regular = int(next(iter(remaining)))
        mapping[regular] = "At-Risk Regulars"
        return mapping

    rank_r = cluster_profile["Recency"].rank(ascending=True)
    rank_f = cluster_profile["Frequency"].rank(ascending=False)
    rank_m = cluster_profile["Monetary"].rank(ascending=False)
    ordered_clusters = ((rank_r + rank_f + rank_m) / 3.0).sort_values().index.tolist()

    base_names = list(SEGMENT_STRATEGIES.keys())
    if n_clusters <= len(base_names):
        idx = np.linspace(0, len(base_names) - 1, n_clusters).round().astype(int)
        names = [base_names[i] for i in idx]
    else:
        names = base_names + [
            f"Segment {i + 1}" for i in range(n_clusters - len(base_names))
        ]
    return dict(zip(ordered_clusters, names))


def fit_customer_segments(
    rfmt_df: pd.DataFrame,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    use_log1p: bool = True,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, KMeans, StandardScaler]:
    """Fit K-Means on log1p-scaled RFMT features and return segmented DataFrame & summary."""
    X_scaled, scaler = preprocess_rfmt_for_clustering(rfmt_df, use_log1p=use_log1p)

    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=random_state,
    )
    segmented = rfmt_df.copy()
    segmented["Cluster"] = kmeans.fit_predict(X_scaled)

    cluster_profile = segmented.groupby("Cluster")[RFMT_FEATURES].mean()
    segment_map = assign_segment_names(cluster_profile)
    segmented["Segment"] = segmented["Cluster"].map(segment_map)

    summary = (
        segmented.groupby(["Cluster", "Segment"])
        .agg(
            Jumlah_Pelanggan=("Customer ID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Total_Monetary=("Monetary", "sum"),
            Avg_Tenure=("Tenure", "mean"),
            Avg_Order_Value=("Avg_Order_Value", "mean"),
        )
        .round(2)
        .reset_index()
    )
    summary["Persentase_Pelanggan"] = (
        summary["Jumlah_Pelanggan"] / len(segmented) * 100
    ).round(2)
    summary["Share_Revenue_Pct"] = (
        summary["Total_Monetary"] / segmented["Monetary"].sum() * 100
    ).round(2)
    summary = summary.sort_values("Avg_Monetary", ascending=False).reset_index(drop=True)

    return segmented, summary, kmeans, scaler


def build_strategy_table(segments_present: list[str]) -> pd.DataFrame:
    """Return business strategy matrix for active segments."""
    rows = []
    for seg in segments_present:
        info = SEGMENT_STRATEGIES.get(seg)
        if info:
            rows.append({"Segment": seg, **info})
    return pd.DataFrame(rows)
