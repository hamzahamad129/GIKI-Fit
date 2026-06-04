# =============================================================================
# FILE: run_all_models.py
# PURPOSE: Run ALL 5 models in one shot and print a final accuracy table.
#
# USAGE (from inside the gikifit_v2 folder):
#   python run_all_models.py
#
# WHAT IT DOES:
#   1. Loads and preprocesses data
#   2. Trains all 5 models in sequence
#   3. Prints accuracy/metric for each model
#   4. Prints a single comparison table at the end
# =============================================================================

import sys, os

# ── Make sure src/ is on the Python path ─────────────────────────────────────
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
sys.path.insert(0, SRC)

import warnings
warnings.filterwarnings('ignore')

from preprocess import load_food_data, load_user_data
from knn_model  import (generate_synthetic_users, prepare_knn_features,
                         find_best_k, GIKIFitKNN, train_goal_classifier)

from model_2_linear_regression import train_linear_regression
from model_3_random_forest     import train_random_forest
from model_4_decision_tree     import train_decision_tree
from model_5_kmeans            import train_kmeans

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
FOOD_FILE = os.path.join(DATA_DIR, 'master_food.csv')
USER_FILE = os.path.join(DATA_DIR, 'survey.xlsx')

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================
print("\n" + "="*65)
print("  🏋️  GIKI-FIT  |  ALL MODELS TRAINING PIPELINE")
print("="*65)

print("\n📂 Loading data...")
food_df = load_food_data(FOOD_FILE)
user_df = load_user_data(USER_FILE)

# =============================================================================
# STEP 2: PREPROCESS
# =============================================================================
print("\n🔬 Generating synthetic users & engineering features...")
combined_df, real_df      = generate_synthetic_users(user_df, n_synthetic=500)
combined_df, feature_cols = prepare_knn_features(combined_df)
real_df, _                = prepare_knn_features(real_df)

print(f"   Feature columns : {feature_cols}")
print(f"   Training samples: {len(combined_df)}  |  Validation: {len(real_df)}")

# =============================================================================
# MODEL 1: KNN
# =============================================================================
print("\n\n" + "─"*65)
print("  🔵  TRAINING MODEL 1 OF 5: KNN")
print("─"*65)

best_k  = find_best_k(combined_df, real_df, feature_cols, k_range=range(3, 12))
knn_reg = GIKIFitKNN(k=best_k)
knn_reg.train(combined_df, real_df, feature_cols)
knn_clf = train_goal_classifier(real_df, feature_cols, k=best_k)

knn_acc    = knn_clf['accuracy']
knn_cv     = knn_clf['cv_scores'].mean()
knn_cv_std = knn_clf['cv_scores'].std()

# =============================================================================
# MODEL 2: LINEAR REGRESSION
# =============================================================================
print("\n\n" + "─"*65)
print("  🔵  TRAINING MODEL 2 OF 5: LINEAR REGRESSION")
print("─"*65)

lr_result = train_linear_regression(combined_df, real_df, feature_cols)
lr_cal_mae = lr_result['results']['calories']['mae']
lr_cal_r2  = lr_result['results']['calories']['r2']

# =============================================================================
# MODEL 3: RANDOM FOREST
# =============================================================================
print("\n\n" + "─"*65)
print("  🔵  TRAINING MODEL 3 OF 5: RANDOM FOREST")
print("─"*65)

rf_result  = train_random_forest(real_df, feature_cols, n_estimators=200)
rf_acc     = rf_result['accuracy']
rf_cv      = rf_result['cv_scores'].mean()
rf_cv_std  = rf_result['cv_scores'].std()

# =============================================================================
# MODEL 4: DECISION TREE
# =============================================================================
print("\n\n" + "─"*65)
print("  🔵  TRAINING MODEL 4 OF 5: DECISION TREE")
print("─"*65)

dt_result  = train_decision_tree(real_df, feature_cols, max_depth=5)
dt_acc     = dt_result['accuracy']
dt_cv      = dt_result['cv_scores'].mean()
dt_cv_std  = dt_result['cv_scores'].std()

# =============================================================================
# MODEL 5: K-MEANS
# =============================================================================
print("\n\n" + "─"*65)
print("  🔵  TRAINING MODEL 5 OF 5: K-MEANS CLUSTERING")
print("─"*65)

km_result  = train_kmeans(real_df, feature_cols, n_clusters=4)
km_sil     = km_result['silhouette_score']
km_ari     = km_result['adjusted_rand']
km_k       = km_result['n_clusters']

# =============================================================================
# FINAL ACCURACY COMPARISON TABLE
# =============================================================================
print("\n\n" + "="*65)
print("  🏆  FINAL ACCURACY COMPARISON — ALL 5 MODELS")
print("="*65)

print("""
┌─────────────────────────────────────────────────────────────┐
│  CLASSIFIERS — Goal Prediction (bulk / cut / maintain / general)
├──────────────────────┬─────────────┬──────────┬─────────────┤
│  Model               │ Test Acc    │ CV Mean  │ CV Std      │
├──────────────────────┼─────────────┼──────────┼─────────────┤""")

classifiers = [
    ("KNN Classifier",  knn_acc, knn_cv, knn_cv_std),
    ("Random Forest",   rf_acc,  rf_cv,  rf_cv_std),
    ("Decision Tree",   dt_acc,  dt_cv,  dt_cv_std),
]
best_cv = max(c[2] for c in classifiers)
for name, acc, cv, std in classifiers:
    bar = " ★BEST" if abs(cv - best_cv) < 1e-9 else "      "
    print(f"│  {name:<20}│  {acc:.3f} ({acc*100:4.1f}%) │  {cv:.3f}  │  ±{std:.3f}    {bar} │")


print("└──────────────────────┴─────────────┴──────────┴─────────────┘")

best_clf = max(classifiers, key=lambda x: x[2])
print(f"\n  ★ Best Classifier (CV Mean): {best_clf[0]}  →  {best_clf[2]:.3f}")

print("""
┌─────────────────────────────────────────────────────────────┐
│  REGRESSORS — Calorie / Macro Prediction                     │
├──────────────────────┬───────────────────┬───────────────────┤
│  Model               │ Calories MAE      │ Calories R²       │
├──────────────────────┼───────────────────┼───────────────────┤""")

# KNN regressor MAE is printed during training; we just note it here
print(f"│  {'KNN Regressor':<20}│  (see output above) │  N/A              │")
print(f"│  {'Linear Regression':<20}│  {lr_cal_mae:>8.1f} kcal    │  {lr_cal_r2:>8.3f}         │")
print("└──────────────────────┴───────────────────┴───────────────────┘")
print("\n  MAE: lower is better  |  R²: 1.0=perfect, 0.0=no better than mean")

print(f"""
┌─────────────────────────────────────────────────────────────┐
│  K-MEANS CLUSTERING (Unsupervised)                           │
├──────────────────────┬─────────────────────────────────────┤
│  Model               │  Metric               │  Value       │
├──────────────────────┼───────────────────────┼──────────────┤
│  K-Means (k={km_k})       │  Silhouette Score     │  {km_sil:.3f}       │
│                      │  Adjusted Rand Index  │  {km_ari:.3f}       │
└──────────────────────┴───────────────────────┴──────────────┘
  Silhouette > 0.5 = well-separated  |  ARI near 1.0 = matches goals
""")

print("="*65)
print("  ✅  ALL 5 MODELS COMPLETE")
print("="*65)
print("""
HOW ACCURACY WAS MEASURED:
  • Classifiers  → Test Accuracy on 25% held-out data (stratified)
                   + CV Mean Accuracy (5-fold cross-validation)
  • Regressors   → MAE (Mean Absolute Error, in kcal or grams)
                   + R² Score (1.0=perfect fit)
  • K-Means      → Silhouette Score (cluster separation)
                   + Adjusted Rand Index (cluster vs goal alignment)
""")
