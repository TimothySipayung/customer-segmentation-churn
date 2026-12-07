"""Leak-free churn modeling, multi-model benchmarking, tuning, OOF risk scoring, and ROI."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CV_FOLDS,
    MODEL_FEATURES,
    OBS_END,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    WINDOW_SENSITIVITY_DAYS,
)


def build_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Return leak-free candidate pipelines (imputation happens strictly inside CV folds)."""
    return {
        "Naive Baseline (Majority)": Pipeline(
            steps=[("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, random_state=random_state),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=5,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_depth=6,
                        min_samples_leaf=20,
                        random_state=random_state,
                    ),
                )
            ]
        ),
    }


def benchmark_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compare candidate models with Stratified K-Fold cross-validation."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]

    results = []
    for name, pipe in build_candidate_models(random_state).items():
        cv = cross_validate(
            pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1
        )
        results.append(
            {
                "Model": name,
                "Accuracy": cv["test_accuracy"].mean(),
                "Precision": cv["test_precision"].mean(),
                "Recall": cv["test_recall"].mean(),
                "F1": cv["test_f1"].mean(),
                "ROC-AUC": cv["test_roc_auc"].mean(),
                "PR-AUC (AP)": cv["test_average_precision"].mean(),
                "PR-AUC Std": cv["test_average_precision"].std(),
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values("PR-AUC (AP)", ascending=False)
        .reset_index(drop=True)
    )


def tune_hist_gb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    n_iter: int = 20,
    random_state: int = RANDOM_STATE,
) -> RandomizedSearchCV:
    """Hyperparameter tuning for HistGradientBoosting optimizing PR-AUC."""
    pipe = Pipeline(
        steps=[("clf", HistGradientBoostingClassifier(random_state=random_state))]
    )
    param_distributions = {
        "clf__learning_rate": [0.02, 0.05, 0.08, 0.1],
        "clf__max_iter": [100, 200, 300],
        "clf__max_depth": [3, 5, 7, None],
        "clf__min_samples_leaf": [10, 20, 40, 60],
        "clf__l2_regularization": [0.0, 0.1, 1.0, 5.0],
    }
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="average_precision",
        cv=skf,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_on_test(
    estimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute comprehensive test-set metrics at a chosen probability threshold."""
    y_prob = estimator.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
    }


def threshold_sweep(
    y_true: pd.Series,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Inspect Precision/Recall trade-off across probability thresholds."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.20, 0.81, 0.05)]

    rows = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        rows.append(
            {
                "Threshold": thr,
                "Prec_Churn": precision_score(y_true, y_pred, zero_division=0),
                "Rec_Churn": recall_score(y_true, y_pred, zero_division=0),
                "F1_Churn": f1_score(y_true, y_pred, zero_division=0),
                "Rec_NonChurn": recall_score(
                    y_true, y_pred, pos_label=0, zero_division=0
                ),
                "Flagged_Customers": int(y_pred.sum()),
                "Flagged_Pct": round(float(y_pred.mean() * 100), 2),
            }
        )
    return pd.DataFrame(rows)


def compute_oof_risk_scores(
    estimator,
    segmented_df: pd.DataFrame,
    features: list[str] = MODEL_FEATURES,
    target: str = TARGET_COL,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score full population via out-of-fold predictions (zero train-set overfitting)."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_probs = cross_val_predict(
        estimator,
        segmented_df[features],
        segmented_df[target],
        cv=skf,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    scored = segmented_df.copy()
    scored["Churn_Prob_OOF"] = oof_probs
    scored["Churn_Pred_OOF"] = (oof_probs >= 0.5).astype(int)
    scored["Revenue_at_Risk"] = scored["Monetary"] * scored["Churn_Prob_OOF"]

    segment_risk = (
        scored.groupby("Segment")
        .agg(
            Jumlah_Pelanggan=("Customer ID", "count"),
            Actual_Churn_Pct=(target, lambda s: round(s.mean() * 100, 2)),
            Avg_Churn_Prob_Pct=("Churn_Prob_OOF", lambda s: round(s.mean() * 100, 2)),
            Total_Monetary=("Monetary", "sum"),
            Revenue_at_Risk=("Revenue_at_Risk", "sum"),
            Avg_Recency=("Recency", "mean"),
        )
        .round(2)
        .sort_values("Avg_Churn_Prob_Pct", ascending=False)
        .reset_index()
    )
    return scored, segment_risk


def simulate_retention_impact(
    scored_df: pd.DataFrame,
    top_risk_pct: float = 0.20,
    retention_success_rate: float = 0.15,
    campaign_cost_per_customer: float = 15.0,
) -> dict[str, float]:
    """Estimate ROI of targeting the top-N% highest Revenue-at-Risk customers."""
    n_target = max(1, int(len(scored_df) * top_risk_pct))
    targeted = scored_df.sort_values("Revenue_at_Risk", ascending=False).head(n_target)

    total_rev_at_risk = float(targeted["Revenue_at_Risk"].sum())
    expected_saved_rev = total_rev_at_risk * retention_success_rate
    total_campaign_cost = n_target * campaign_cost_per_customer
    net_impact = expected_saved_rev - total_campaign_cost
    roi_pct = (
        (net_impact / total_campaign_cost * 100) if total_campaign_cost > 0 else 0.0
    )

    return {
        "Targeted_Customers": n_target,
        "Targeted_Pct": round(top_risk_pct * 100, 1),
        "Targeted_Revenue_at_Risk": round(total_rev_at_risk, 2),
        "Assumed_Retention_Lift_Pct": round(retention_success_rate * 100, 1),
        "Expected_Saved_Revenue": round(expected_saved_rev, 2),
        "Campaign_Cost": round(total_campaign_cost, 2),
        "Estimated_Net_Benefit": round(net_impact, 2),
        "Estimated_ROI_Pct": round(roi_pct, 1),
    }


def run_window_sensitivity(
    orders_df: pd.DataFrame,
    rfmt_df: pd.DataFrame,
    windows: list[int] = WINDOW_SENSITIVITY_DAYS,
    obs_end: pd.Timestamp = OBS_END,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate model robustness across multiple future churn label windows."""
    max_date = orders_df["InvoiceDate"].max()
    rows = []

    for window in windows:
        label_start = obs_end + pd.Timedelta(days=1)
        label_end = min(obs_end + pd.Timedelta(days=window), max_date)
        df_label_w = orders_df[
            (orders_df["InvoiceDate"] >= label_start)
            & (orders_df["InvoiceDate"] <= label_end)
        ]
        active_w = set(df_label_w["Customer ID"].unique())
        y_w = (~rfmt_df["Customer ID"].isin(active_w)).astype(int)

        X_tr, X_te, y_tr, y_te = train_test_split(
            rfmt_df[MODEL_FEATURES],
            y_w,
            test_size=TEST_SIZE,
            random_state=random_state,
            stratify=y_w,
        )

        model = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=6, random_state=random_state
        )
        model.fit(X_tr, y_tr)
        y_prob = model.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        y_base_prob = baseline.predict_proba(X_te)[:, 1]

        rows.append(
            {
                "Window_Days": window,
                "Churn_Rate_Pct": round(float(y_w.mean() * 100), 2),
                "Model_F1": round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
                "Model_PR_AUC": round(float(average_precision_score(y_te, y_prob)), 4),
                "Baseline_PR_AUC": round(
                    float(average_precision_score(y_te, y_base_prob)), 4
                ),
                "PR_AUC_Gain": round(
                    float(
                        average_precision_score(y_te, y_prob)
                        - average_precision_score(y_te, y_base_prob)
                    ),
                    4,
                ),
            }
        )
    return pd.DataFrame(rows)
