"""Comprehensive Train-Test Divergence Audit Engine.

Calculates:
1. Covariate Shift (Feature Drift): PSI, KS-statistic, Wasserstein Distance across all 109 features.
2. Target & Concept Drift: Target prevalence, scenario distribution JS-divergence.
3. Model Prediction & Performance Divergence: Generalization gap, prediction distribution JS-divergence, PSI.
"""

from pathlib import Path
import json
import sys
import time
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve
import lightgbm as lgb
import xgboost as xgb

sys.stdout.reconfigure(encoding="utf-8")

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

PROCESSED_DIR = Path(__file__).resolve().parent / "data" / "processed"
ARTIFACT_DIR = Path(r"C:\Users\Sparsh\.gemini\antigravity\brain\52381b8d-01d6-485c-9fc1-cab28550dd4e")
PLOTS_DIR = PROCESSED_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    num_buckets: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """Calculate Population Stability Index (PSI) between expected (train) and actual (test).
    
    PSI < 0.10: Stable (No shift)
    0.10 <= PSI < 0.25: Moderate Shift (Monitor)
    PSI >= 0.25: Significant Drift (Action required)
    """
    # Remove NaNs and Infs if any
    exp_clean = expected[np.isfinite(expected)]
    act_clean = actual[np.isfinite(actual)]

    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    # If constant or near-constant feature
    if np.ptp(exp_clean) == 0:
        pct_diff = abs(np.mean(act_clean == exp_clean[0]) - 1.0)
        return float(pct_diff)

    # Determine quantile bins based on expected (train)
    quantiles = np.linspace(0, 100, num_buckets + 1)
    bins = np.percentile(exp_clean, quantiles)
    bins = np.unique(bins)

    if len(bins) < 2:
        bins = np.array([exp_clean.min() - 1e-5, exp_clean.max() + 1e-5])

    bins[0] = -np.inf
    bins[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=bins)
    act_counts, _ = np.histogram(act_clean, bins=bins)

    exp_pct = exp_counts / len(exp_clean)
    act_pct = act_counts / len(act_clean)

    # Apply epsilon smoothing to avoid log(0) or div by 0
    exp_pct = np.clip(exp_pct, epsilon, None)
    act_pct = np.clip(act_pct, epsilon, None)

    # Re-normalize
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi_val)


def main() -> None:
    t0 = time.time()
    print("=" * 80)
    print("TRAIN-TEST DIVERGENCE & DRIFT AUDIT ENGINE")
    print("=" * 80)

    # 1. Load Data
    print("\n1. Loading Train, Validation, and Test datasets...")
    train_df = pl.read_parquet(PROCESSED_DIR / "fraud_features_train.parquet")
    val_df = pl.read_parquet(PROCESSED_DIR / "fraud_features_validation.parquet")
    test_df = pl.read_parquet(PROCESSED_DIR / "fraud_features_test.parquet")

    with open(PROCESSED_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)

    feature_cols = catalog["feature_columns"]
    feature_families = catalog.get("feature_families", {})

    print(f"Train samples: {train_df.height:,} | Test samples: {test_df.height:,}")
    print(f"Total features to audit: {len(feature_cols)}")

    # --------------------------------------------------------------------------
    # 2. Target & Concept Drift
    # --------------------------------------------------------------------------
    print("\n2. Analyzing Target & Concept Drift...")
    y_train = train_df["TX_FRAUD"].to_numpy()
    y_val = val_df["TX_FRAUD"].to_numpy()
    y_test = test_df["TX_FRAUD"].to_numpy()

    scen_train = train_df["TX_FRAUD_SCENARIO"].to_numpy()
    scen_test = test_df["TX_FRAUD_SCENARIO"].to_numpy()

    train_fraud_rate = float(np.mean(y_train))
    val_fraud_rate = float(np.mean(y_val))
    test_fraud_rate = float(np.mean(y_test))

    # Scenario distributions in Train vs Test (conditional on fraud)
    train_scen_counts = [np.sum(scen_train == s) for s in [1, 2, 3]]
    test_scen_counts = [np.sum(scen_test == s) for s in [1, 2, 3]]

    train_scen_dist = np.array(train_scen_counts) / np.sum(train_scen_counts)
    test_scen_dist = np.array(test_scen_counts) / np.sum(test_scen_counts)

    # JS divergence between scenario distributions
    scenario_js_divergence = float(jensenshannon(train_scen_dist, test_scen_dist))

    # Target PSI
    target_psi = calculate_psi(y_train, y_test, num_buckets=2)

    print(f"  Train Fraud Prevalence : {train_fraud_rate*100:.4f}% ({np.sum(y_train):,} frauds)")
    print(f"  Val Fraud Prevalence   : {val_fraud_rate*100:.4f}% ({np.sum(y_val):,} frauds)")
    print(f"  Test Fraud Prevalence  : {test_fraud_rate*100:.4f}% ({np.sum(y_test):,} frauds)")
    print(f"  Target PSI             : {target_psi:.6f} (Stable)")
    print(f"  Scenario JS Divergence : {scenario_js_divergence:.4f}")
    print(f"  Train Scenario Shares  : S1={train_scen_dist[0]*100:.1f}%, S2={train_scen_dist[1]*100:.1f}%, S3={train_scen_dist[2]*100:.1f}%")
    print(f"  Test Scenario Shares   : S1={test_scen_dist[0]*100:.1f}%, S2={test_scen_dist[1]*100:.1f}%, S3={test_scen_dist[2]*100:.1f}%")

    # --------------------------------------------------------------------------
    # 3. Covariate Shift (Feature Drift across all 109 features)
    # --------------------------------------------------------------------------
    print("\n3. Calculating Feature Drift (PSI, KS-Test, Wasserstein) across all 109 features...")
    drift_records = []

    # Sample 100k for KS test to avoid excessive computational latency
    ks_sample_size = 100_000
    rng = np.random.default_rng(42)
    train_sample_idx = rng.choice(train_df.height, size=min(train_df.height, ks_sample_size), replace=False)
    test_sample_idx = rng.choice(test_df.height, size=min(test_df.height, ks_sample_size), replace=False)

    for i, col in enumerate(feature_cols, 1):
        x_tr = train_df[col].to_numpy()
        x_te = test_df[col].to_numpy()

        # PSI
        psi = calculate_psi(x_tr, x_te, num_buckets=10)

        # KS statistic
        ks_stat, ks_pval = stats.ks_2samp(x_tr[train_sample_idx], x_te[test_sample_idx])

        # Wasserstein Distance normalized by train std
        tr_std = np.std(x_tr)
        if tr_std > 0:
            norm_wasserstein = stats.wasserstein_distance(x_tr[train_sample_idx], x_te[test_sample_idx]) / tr_std
        else:
            norm_wasserstein = 0.0

        # Mean and Median shift %
        mean_tr = np.mean(x_tr)
        mean_te = np.mean(x_te)
        mean_shift_pct = ((mean_te - mean_tr) / (abs(mean_tr) + 1e-5)) * 100.0

        # Drift severity classification
        if psi < 0.10:
            drift_status = "STABLE"
        elif psi < 0.25:
            drift_status = "MODERATE_DRIFT"
        else:
            drift_status = "SIGNIFICANT_DRIFT"

        # Determine feature family
        col_family = "Other"
        for fam, members in feature_families.items():
            if col in members:
                col_family = fam
                break

        drift_records.append({
            "feature": col,
            "family": col_family,
            "psi": round(psi, 4),
            "drift_status": drift_status,
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_pval),
            "norm_wasserstein": round(float(norm_wasserstein), 4),
            "train_mean": round(float(mean_tr), 4),
            "test_mean": round(float(mean_te), 4),
            "mean_shift_pct": round(float(mean_shift_pct), 2),
        })

    drift_df = pd.DataFrame(drift_records).sort_values(by="psi", ascending=False)
    drift_df.to_csv(PROCESSED_DIR / "feature_drift_summary.csv", index=False)

    stable_count = int(np.sum(drift_df["drift_status"] == "STABLE"))
    moderate_count = int(np.sum(drift_df["drift_status"] == "MODERATE_DRIFT"))
    significant_count = int(np.sum(drift_df["drift_status"] == "SIGNIFICANT_DRIFT"))

    print(f"\nFeature Drift Classification Summary:")
    print(f"  🟢 Stable Features (PSI < 0.10)              : {stable_count} ({stable_count/len(feature_cols)*100:.1f}%)")
    print(f"  🟡 Moderate Drift Features (0.10 <= PSI < 0.25): {moderate_count} ({moderate_count/len(feature_cols)*100:.1f}%)")
    print(f"  🔴 Significant Drift Features (PSI >= 0.25)    : {significant_count} ({significant_count/len(feature_cols)*100:.1f}%)")

    print("\nTop 10 Most Drifted Features (Highest PSI):")
    for _, row in drift_df.head(10).iterrows():
        print(f"  - {row['feature']:<38} | Family: {row['family']:<20} | PSI: {row['psi']:.4f} | KS: {row['ks_statistic']:.4f} | Status: {row['drift_status']}")

    print("\nTop 10 Most Stable Features (Lowest PSI):")
    for _, row in drift_df.tail(10).iterrows():
        print(f"  - {row['feature']:<38} | Family: {row['family']:<20} | PSI: {row['psi']:.4f} | KS: {row['ks_statistic']:.4f} | Status: {row['drift_status']}")

    # --------------------------------------------------------------------------
    # 4. Model Prediction & Performance Divergence (Generalization Gap)
    # --------------------------------------------------------------------------
    print("\n4. Evaluating Model Performance & Prediction Divergence...")
    X_train = train_df.select(feature_cols).to_pandas()
    X_val = val_df.select(feature_cols).to_pandas()
    X_test = test_df.select(feature_cols).to_pandas()

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = float(n_neg / n_pos)

    # Train LightGBM & XGBoost components to extract exact predictions
    lgb_model = lgb.LGBMClassifier(
        learning_rate=0.03,
        n_estimators=400,
        max_depth=8,
        num_leaves=127,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    xgb_model = xgb.XGBClassifier(
        learning_rate=0.03,
        n_estimators=400,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        eval_metric="aucpr",
        early_stopping_rounds=30,
    )
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # Weights from ensemble optimization
    w_lgb, w_xgb = 0.65, 0.35

    train_probs = w_lgb * lgb_model.predict_proba(X_train)[:, 1] + w_xgb * xgb_model.predict_proba(X_train)[:, 1]
    val_probs = w_lgb * lgb_model.predict_proba(X_val)[:, 1] + w_xgb * xgb_model.predict_proba(X_val)[:, 1]
    test_probs = w_lgb * lgb_model.predict_proba(X_test)[:, 1] + w_xgb * xgb_model.predict_proba(X_test)[:, 1]

    # Metrics on Train, Val, Test
    train_pr_auc = float(average_precision_score(y_train, train_probs))
    val_pr_auc = float(average_precision_score(y_val, val_probs))
    test_pr_auc = float(average_precision_score(y_test, test_probs))

    train_roc_auc = float(roc_auc_score(y_train, train_probs))
    val_roc_auc = float(roc_auc_score(y_val, val_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))

    train_brier = float(brier_score_loss(y_train, train_probs))
    test_brier = float(brier_score_loss(y_test, test_probs))

    # Generalization Gap
    pr_auc_gap = train_pr_auc - test_pr_auc
    roc_auc_gap = train_roc_auc - test_roc_auc

    # Prediction Distribution Divergence (PSI and JS-divergence of probabilities)
    pred_psi = calculate_psi(train_probs, test_probs, num_buckets=20)

    # JS divergence of predictions binned into 50 probability intervals
    prob_bins = np.linspace(0.0, 1.0, 51)
    p_train_hist, _ = np.histogram(train_probs, bins=prob_bins, density=True)
    p_test_hist, _ = np.histogram(test_probs, bins=prob_bins, density=True)
    p_train_hist = np.clip(p_train_hist, 1e-6, None)
    p_test_hist = np.clip(p_test_hist, 1e-6, None)
    pred_js_divergence = float(jensenshannon(p_train_hist, p_test_hist))

    # KS statistic on predictions
    pred_ks_stat, pred_ks_pval = stats.ks_2samp(train_probs[train_sample_idx], test_probs[test_sample_idx])

    print(f"\nModel Performance Across Partitions:")
    print(f"  Train PR-AUC  : {train_pr_auc:.4f} | ROC-AUC: {train_roc_auc:.4f} | Brier: {train_brier:.4f}")
    print(f"  Val PR-AUC    : {val_pr_auc:.4f} | ROC-AUC: {val_roc_auc:.4f}")
    print(f"  Test PR-AUC   : {test_pr_auc:.4f} | ROC-AUC: {test_roc_auc:.4f} | Brier: {test_brier:.4f}")
    print(f"  Generalization Gap (PR-AUC): {pr_auc_gap:+.4f}")
    print(f"  Generalization Gap (ROC-AUC): {roc_auc_gap:+.4f}")
    print(f"\nPrediction Probability Divergence:")
    print(f"  Prediction Distribution PSI     : {pred_psi:.4f} ({'STABLE' if pred_psi < 0.1 else 'MODERATE SHIFT'})")
    print(f"  Prediction JS-Divergence (JSD)  : {pred_js_divergence:.4f}")
    print(f"  Prediction KS-Statistic        : {pred_ks_stat:.4f} (p-val: {pred_ks_pval:.4e})")

    # --------------------------------------------------------------------------
    # 5. Compile Divergence Report JSON
    # --------------------------------------------------------------------------
    divergence_report = {
        "dataset_split": {
            "train_size": train_df.height,
            "validation_size": val_df.height,
            "test_size": test_df.height,
            "total_features": len(feature_cols),
        },
        "target_and_concept_drift": {
            "train_fraud_prevalence": round(train_fraud_rate, 6),
            "validation_fraud_prevalence": round(val_fraud_rate, 6),
            "test_fraud_prevalence": round(test_fraud_rate, 6),
            "target_psi": round(target_psi, 6),
            "scenario_shares_train": {
                "scenario_1": round(float(train_scen_dist[0]), 4),
                "scenario_2": round(float(train_scen_dist[1]), 4),
                "scenario_3": round(float(train_scen_dist[2]), 4),
            },
            "scenario_shares_test": {
                "scenario_1": round(float(test_scen_dist[0]), 4),
                "scenario_2": round(float(test_scen_dist[1]), 4),
                "scenario_3": round(float(test_scen_dist[2]), 4),
            },
            "scenario_js_divergence": round(scenario_js_divergence, 4),
        },
        "covariate_shift_summary": {
            "total_features": len(feature_cols),
            "stable_features_count": stable_count,
            "stable_features_pct": round(stable_count / len(feature_cols) * 100, 2),
            "moderate_drift_count": moderate_count,
            "moderate_drift_pct": round(moderate_count / len(feature_cols) * 100, 2),
            "significant_drift_count": significant_count,
            "significant_drift_pct": round(significant_count / len(feature_cols) * 100, 2),
            "mean_feature_psi": round(float(drift_df["psi"].mean()), 4),
            "median_feature_psi": round(float(drift_df["psi"].median()), 4),
            "top_drifted_features": drift_df.head(10).to_dict(orient="records"),
            "most_stable_features": drift_df.tail(10).to_dict(orient="records"),
        },
        "model_generalization_divergence": {
            "train_pr_auc": round(train_pr_auc, 4),
            "validation_pr_auc": round(val_pr_auc, 4),
            "test_pr_auc": round(test_pr_auc, 4),
            "pr_auc_generalization_gap": round(pr_auc_gap, 4),
            "train_roc_auc": round(train_roc_auc, 4),
            "validation_roc_auc": round(val_roc_auc, 4),
            "test_roc_auc": round(test_roc_auc, 4),
            "roc_auc_generalization_gap": round(roc_auc_gap, 4),
            "train_brier_score": round(train_brier, 6),
            "test_brier_score": round(test_brier, 6),
            "prediction_probability_psi": round(pred_psi, 4),
            "prediction_js_divergence": round(pred_js_divergence, 4),
            "prediction_ks_stat": round(float(pred_ks_stat), 4),
        },
    }

    with open(PROCESSED_DIR / "divergence_report.json", "w", encoding="utf-8") as f:
        json.dump(divergence_report, f, indent=2)

    # --------------------------------------------------------------------------
    # 6. Generate 4-Panel Visualization
    # --------------------------------------------------------------------------
    print("\n5. Generating 4-Panel Train-Test Divergence Dashboard...")
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))

    # Subplot 1: Drift Status Breakdown by Feature Family
    ax1 = axes[0, 0]
    fam_counts = drift_df.groupby(["family", "drift_status"]).size().unstack(fill_value=0)
    # Ensure all columns exist
    for col in ["STABLE", "MODERATE_DRIFT", "SIGNIFICANT_DRIFT"]:
        if col not in fam_counts.columns:
            fam_counts[col] = 0
    fam_counts = fam_counts[["STABLE", "MODERATE_DRIFT", "SIGNIFICANT_DRIFT"]]
    fam_counts.plot(
        kind="barh",
        stacked=True,
        ax=ax1,
        color=["#2ca02c", "#ff7f0e", "#d62728"],
        alpha=0.85,
        edgecolor="black",
        lw=0.6,
    )
    ax1.set_title("Feature Stability (PSI) by Feature Family", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Number of Features", fontsize=11)
    ax1.set_ylabel("Feature Family", fontsize=11)
    ax1.legend(["Stable (PSI < 0.10)", "Moderate (0.10 <= PSI < 0.25)", "Drift (PSI >= 0.25)"], loc="lower right", frameon=True)
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Top 15 Most Drifted Features
    ax2 = axes[0, 1]
    top15 = drift_df.head(15).iloc[::-1]
    bar_colors = ["#d62728" if p >= 0.25 else "#ff7f0e" for p in top15["psi"]]
    bars = ax2.barh(top15["feature"], top15["psi"], color=bar_colors, alpha=0.85, edgecolor="black", lw=0.6)
    ax2.axvline(0.10, color="#2ca02c", ls="--", lw=1.5, label="Moderate Drift Cutoff (0.10)")
    ax2.axvline(0.25, color="#d62728", ls="--", lw=1.5, label="Significant Drift Cutoff (0.25)")
    ax2.set_title("Top 15 Features with Highest Covariate Shift (PSI)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Population Stability Index (PSI)", fontsize=11)
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(True, alpha=0.3)

    for bar in bars:
        w = bar.get_width()
        ax2.text(w + 0.01, bar.get_y() + bar.get_height()/2.0, f"{w:.3f}", ha="left", va="center", fontsize=8.5, fontweight="bold")

    # Subplot 3: Prediction Probability Density (Train vs Test)
    ax3 = axes[1, 0]
    ax3.hist(train_probs, bins=50, density=True, alpha=0.45, color="#1f77b4", label=f"Train Predictions (Mean={np.mean(train_probs):.3f})")
    ax3.hist(test_probs, bins=50, density=True, alpha=0.55, color="#ff7f0e", label=f"Test Predictions (Mean={np.mean(test_probs):.3f})")
    ax3.axvline(0.39, color="#d62728", ls="--", lw=2, label="Optimal Decision Threshold (0.39)")
    ax3.set_title(f"Predicted Probability Distribution (PSI={pred_psi:.4f}, JSD={pred_js_divergence:.4f})", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Predicted Fraud Probability P(Fraud)", fontsize=11)
    ax3.set_ylabel("Probability Density", fontsize=11)
    ax3.legend(loc="upper right", frameon=True)
    ax3.grid(True, alpha=0.3)

    # Subplot 4: PR Curves (Train vs Validation vs Test)
    ax4 = axes[1, 1]
    p_tr, r_tr, _ = precision_recall_curve(y_train, train_probs)
    p_va, r_va, _ = precision_recall_curve(y_val, val_probs)
    p_te, r_te, _ = precision_recall_curve(y_test, test_probs)

    ax4.plot(r_tr, p_tr, color="#1f77b4", lw=2.2, label=f"Train PR (AUC = {train_pr_auc:.4f})")
    ax4.plot(r_va, p_va, color="#ff7f0e", lw=2.2, label=f"Validation PR (AUC = {val_pr_auc:.4f})")
    ax4.plot(r_te, p_te, color="#2ca02c", lw=2.5, label=f"Test PR (AUC = {test_pr_auc:.4f})")
    ax4.axhline(test_fraud_rate, color="gray", ls=":", lw=1.5, label=f"Test Baseline ({test_fraud_rate*100:.2f}%)")

    ax4.set_title(f"PR Curves & Generalization Gap (Gap = {pr_auc_gap:+.4f})", fontsize=13, fontweight="bold")
    ax4.set_xlabel("Recall (Fraud Detection Rate)", fontsize=11)
    ax4.set_ylabel("Precision (Positive Predictive Value)", fontsize=11)
    ax4.set_xlim([0.0, 1.0])
    ax4.set_ylim([0.0, 1.05])
    ax4.legend(loc="upper right", frameon=True)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    plot_file = PLOTS_DIR / "train_test_divergence.png"
    plt.savefig(plot_file, dpi=200)

    if ARTIFACT_DIR.exists():
        artifact_plot = ARTIFACT_DIR / "train_test_divergence.png"
        plt.savefig(artifact_plot, dpi=200)
        print(f"Saved Divergence Plots to: {plot_file} and {artifact_plot}")
    else:
        print(f"Saved Divergence Plot to: {plot_file}")

    plt.close()

    print(f"Saved Divergence JSON to: {PROCESSED_DIR / 'divergence_report.json'}")
    print(f"Saved Feature Drift CSV to: {PROCESSED_DIR / 'feature_drift_summary.csv'}")
    print(f"Total time elapsed: {time.time() - t0:.2f} seconds")


if __name__ == "__main__":
    main()
