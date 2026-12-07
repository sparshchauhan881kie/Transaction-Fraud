"""Extract, calculate, and rank feature importances for all 109 features."""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"

PROCESSED_DIR = Path(__file__).resolve().parent / "data" / "processed"
ARTIFACT_DIR = Path(r"C:\Users\Sparsh\.gemini\antigravity\brain\52381b8d-01d6-485c-9fc1-cab28550dd4e")
PLOTS_DIR = PROCESSED_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

print("1. Loading datasets and catalog...")
train_df = pl.read_parquet(PROCESSED_DIR / "fraud_features_train.parquet")
val_df = pl.read_parquet(PROCESSED_DIR / "fraud_features_validation.parquet")

with open(PROCESSED_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
    catalog = json.load(f)

feature_cols = catalog["feature_columns"]
feature_families = catalog.get("feature_families", {})

X_train = train_df.select(feature_cols).to_pandas()
y_train = train_df["TX_FRAUD"].to_numpy()

X_val = val_df.select(feature_cols).to_pandas()
y_val = val_df["TX_FRAUD"].to_numpy()

n_neg = int(np.sum(y_train == 0))
n_pos = int(np.sum(y_train == 1))
scale_pos_weight = float(n_neg / n_pos)

print(f"2. Training LightGBM and XGBoost to extract split & gain importances on {len(feature_cols)} features...")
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

# 3. Extract importances
lgb_gain = lgb_model.booster_.feature_importance(importance_type="gain")
lgb_split = lgb_model.booster_.feature_importance(importance_type="split")

xgb_booster = xgb_model.get_booster()
xgb_score_gain = xgb_booster.get_score(importance_type="gain")
xgb_score_weight = xgb_booster.get_score(importance_type="weight")

xgb_gain = np.array([xgb_score_gain.get(col, 0.0) for col in feature_cols])
xgb_split = np.array([xgb_score_weight.get(col, 0.0) for col in feature_cols])

# Normalize gains to percentage (0 - 100%)
lgb_norm_gain = (lgb_gain / np.sum(lgb_gain)) * 100.0 if np.sum(lgb_gain) > 0 else np.zeros_like(lgb_gain)
xgb_norm_gain = (xgb_gain / np.sum(xgb_gain)) * 100.0 if np.sum(xgb_gain) > 0 else np.zeros_like(xgb_gain)

# Blended ensemble importance (weights: 65% LightGBM + 35% XGBoost)
ensemble_norm_gain = 0.65 * lgb_norm_gain + 0.35 * xgb_norm_gain

# Map family
feat_to_fam = {}
for fam, cols in feature_families.items():
    for c in cols:
        feat_to_fam[c] = fam

importance_df = pd.DataFrame({
    "feature": feature_cols,
    "family": [feat_to_fam.get(c, "Other") for c in feature_cols],
    "ensemble_importance_pct": ensemble_norm_gain,
    "lgb_gain_pct": lgb_norm_gain,
    "xgb_gain_pct": xgb_norm_gain,
    "lgb_raw_gain": lgb_gain,
    "xgb_raw_gain": xgb_gain,
    "lgb_split_count": lgb_split,
    "xgb_split_count": xgb_split,
}).sort_values(by="ensemble_importance_pct", ascending=False).reset_index(drop=True)

importance_df["rank"] = np.arange(1, len(importance_df) + 1)
importance_df["cumulative_importance_pct"] = importance_df["ensemble_importance_pct"].cumsum()

# Reorder columns
cols_order = [
    "rank", "feature", "family", "ensemble_importance_pct",
    "cumulative_importance_pct", "lgb_gain_pct", "xgb_gain_pct",
    "lgb_raw_gain", "xgb_raw_gain", "lgb_split_count", "xgb_split_count"
]
importance_df = importance_df[cols_order]

# Save to CSV
csv_path = PROCESSED_DIR / "feature_importance_all_109.csv"
importance_df.to_csv(csv_path, index=False)
print(f"Saved full feature importance CSV to: {csv_path}")

# Save family aggregation
family_summary = importance_df.groupby("family").agg(
    feature_count=("feature", "count"),
    total_importance_pct=("ensemble_importance_pct", "sum"),
    avg_importance_pct=("ensemble_importance_pct", "mean"),
).sort_values(by="total_importance_pct", ascending=False).reset_index()

family_csv_path = PROCESSED_DIR / "feature_importance_by_family.csv"
family_summary.to_csv(family_csv_path, index=False)
print(f"Saved feature family summary CSV to: {family_csv_path}")

# Save JSON
json_path = PROCESSED_DIR / "feature_importance_all_109.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump({
        "total_features": len(feature_cols),
        "family_summary": family_summary.to_dict(orient="records"),
        "top_features": importance_df.head(30).to_dict(orient="records"),
        "all_features_ranked": importance_df.to_dict(orient="records"),
    }, f, indent=2)

# Generate Plot
fig, axes = plt.subplots(1, 2, figsize=(18, 10))

# Plot 1: Top 25 Feature Importances
ax1 = axes[0]
top25 = importance_df.head(25).iloc[::-1]
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(top25)))
bars = ax1.barh(top25["feature"], top25["ensemble_importance_pct"], color=colors, edgecolor="black", lw=0.5)
ax1.set_title("Top 25 Most Important Features (Ensemble Blended Gain %)", fontsize=13, fontweight="bold")
ax1.set_xlabel("Blended Importance (% of Total Gain)", fontsize=11)
ax1.grid(True, alpha=0.3)

for bar in bars:
    w = bar.get_width()
    ax1.text(w + 0.1, bar.get_y() + bar.get_height()/2.0, f"{w:.2f}%", ha="left", va="center", fontsize=8.5, fontweight="bold")

# Plot 2: Importance by Feature Family
ax2 = axes[1]
fam_sorted = family_summary.iloc[::-1]
colors_fam = plt.cm.plasma(np.linspace(0.2, 0.85, len(fam_sorted)))
bars2 = ax2.barh(fam_sorted["family"], fam_sorted["total_importance_pct"], color=colors_fam, edgecolor="black", lw=0.5)
ax2.set_title("Predictive Contribution by Feature Family (% of Total Gain)", fontsize=13, fontweight="bold")
ax2.set_xlabel("Total Family Importance (%)", fontsize=11)
ax2.grid(True, alpha=0.3)

for bar in bars2:
    w = bar.get_width()
    ax2.text(w + 0.3, bar.get_y() + bar.get_height()/2.0, f"{w:.1f}%", ha="left", va="center", fontsize=9, fontweight="bold")

plt.tight_layout()

plot_out = PLOTS_DIR / "feature_importance_distribution.png"
plt.savefig(plot_out, dpi=200)

if ARTIFACT_DIR.exists():
    artifact_plot = ARTIFACT_DIR / "feature_importance_distribution.png"
    plt.savefig(artifact_plot, dpi=200)
    print(f"Saved feature importance plots to: {plot_out} and {artifact_plot}")
else:
    print(f"Saved feature importance plot to: {plot_out}")

plt.close()

print("\n--- TOP 25 FEATURES PREVIEW ---")
for _, r in importance_df.head(25).iterrows():
    print(f"Rank {int(r['rank']):2d} | {r['feature']:<40} | {r['family']:<20} | {r['ensemble_importance_pct']:.2f}% (Cumul: {r['cumulative_importance_pct']:.2f}%)")

print("\n--- IMPORTANCE BY FEATURE FAMILY ---")
for _, r in family_summary.iterrows():
    print(f"Family: {r['family']:<22} | Features: {int(r['feature_count']):2d} | Total Gain: {r['total_importance_pct']:.2f}%")
