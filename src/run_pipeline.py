"""End-to-end CLI pipeline for Customer Segmentation & Churn Prediction.

Usage:
    python -m src.run_pipeline --data data/raw/online_retail_II.xlsx
"""

import argparse
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_N_CLUSTERS,
    MODEL_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_loader import aggregate_to_orders, clean_transactions, load_raw_retail_data
from src.features import (
    attach_churn_label,
    build_rfmt_features,
    split_observation_and_label,
)
from src.modeling import (
    benchmark_models,
    compute_oof_risk_scores,
    evaluate_on_test,
    run_window_sensitivity,
    simulate_retention_impact,
    tune_hist_gb,
)
from src.segmentation import fit_customer_segments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RFMT Customer Segmentation & Churn Prediction pipeline."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to online_retail_II.xlsx (or CSV). Defaults to data/raw/online_retail_II.xlsx.",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=DEFAULT_N_CLUSTERS,
        help="Number of K-Means customer segments (default: 4).",
    )
    args = parser.parse_args()

    print("[1/6] Loading and cleaning transactions...")
    raw_df = load_raw_retail_data(args.data)
    clean_df = clean_transactions(raw_df)
    orders_df = aggregate_to_orders(clean_df)
    print(f"      Valid orders: {len(orders_df):,} | Unique customers: {orders_df['Customer ID'].nunique():,}")

    print("[2/6] Building leak-free temporal split & RFMT features...")
    df_obs, df_label = split_observation_and_label(orders_df)
    rfmt_df = build_rfmt_features(df_obs)
    rfmt_labeled = attach_churn_label(rfmt_df, df_label)
    print(
        f"      Observation customers: {len(rfmt_labeled):,} | "
        f"Churn rate (180d): {rfmt_labeled[TARGET_COL].mean() * 100:.2f}%"
    )

    print(f"[3/6] Fitting K-Means segmentation (log1p + StandardScaler, K={args.clusters})...")
    segmented_df, seg_summary, _, _ = fit_customer_segments(
        rfmt_labeled, n_clusters=args.clusters
    )
    print(seg_summary.to_string(index=False))

    print("\n[4/6] Benchmarking churn models (5-Fold Stratified CV)...")
    X_train, X_test, y_train, y_test = train_test_split(
        segmented_df[MODEL_FEATURES],
        segmented_df[TARGET_COL],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=segmented_df[TARGET_COL],
    )
    bench_df = benchmark_models(X_train, y_train)
    print(bench_df.round(4).to_string(index=False))

    print("\n[5/6] Tuning HistGradientBoosting & evaluating on holdout test set...")
    search = tune_hist_gb(X_train, y_train)
    best_model = search.best_estimator_
    test_metrics = evaluate_on_test(best_model, X_test, y_test)
    print(f"      Best CV PR-AUC: {search.best_score_:.4f} | Params: {search.best_params_}")
    print(f"      Holdout Test Metrics: { {k: round(v, 4) for k, v in test_metrics.items()} }")

    print("\n[6/6] Computing OOF risk scores & Business Impact Simulation...")
    scored_df, risk_summary = compute_oof_risk_scores(best_model, segmented_df)
    print(risk_summary.to_string(index=False))

    impact = simulate_retention_impact(scored_df)
    print("\n=== Retention Campaign Simulation (Top 20% Revenue-at-Risk) ===")
    for k, v in impact.items():
        print(f"  {k:<30}: {v:,}" if isinstance(v, (int, float)) else f"  {k:<30}: {v}")

    win_df = run_window_sensitivity(orders_df, rfmt_df)
    print("\n=== Label Window Sensitivity ===")
    print(win_df.to_string(index=False))

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = DATA_PROCESSED_DIR / "customer_segments_and_churn_scores.csv"
    scored_df.to_csv(out_csv, index=False)
    print(f"\nSaved scored customer table to: {out_csv}")


if __name__ == "__main__":
    main()
