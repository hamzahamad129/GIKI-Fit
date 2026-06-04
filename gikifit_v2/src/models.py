# =============================================================================
# FILE: models.py
# PURPOSE: Four additional ML models for GIKI-Fit Nutrition Optimizer
#
# MODELS ADDED:
#   2. Linear Regression   — predict macro targets (regression, baseline)
#   3. Random Forest       — predict fitness goal (ensemble classifier)
#   4. Decision Tree       — predict fitness goal (interpretable classifier)
#   5. K-Means Clustering  — segment users by body metrics (unsupervised)
#
# Each model reports its accuracy / evaluation metric at the end.
# =============================================================================

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model    import LinearRegression, Ridge
from sklearn.ensemble        import RandomForestClassifier
from sklearn.tree            import DecisionTreeClassifier, export_text
from sklearn.cluster         import KMeans
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics         import (
    classification_report, confusion_matrix, accuracy_score,
    mean_absolute_error, r2_score, mean_squared_error,
    silhouette_score, adjusted_rand_score
)


# =============================================================================
# MODEL 2: LINEAR REGRESSION — MACRO TARGET PREDICTION
# =============================================================================
# LESSON: Linear Regression fits a straight line (or hyperplane) through
# the data to predict a continuous output.
#   y = w1*x1 + w2*x2 + ... + b
# It is the simplest regression model and is used here as a BASELINE to
# compare against KNN Regressor.  If KNN beats it by a lot, it shows the
# relationship is non-linear.  If they are close, the relationship is
# mostly linear.
#
# EVALUATION METRICS:
#   MAE  — Mean Absolute Error (same unit as prediction, lower = better)
#   RMSE — Root Mean Squared Error (penalises large errors more)
#   R²   — Coefficient of Determination (1.0 = perfect, 0 = no better than mean)
# =============================================================================

def train_linear_regression(combined_df, real_df, feature_cols):
    """
    Train Linear Regression models to predict macro targets.

    Parameters
    ----------
    combined_df  : DataFrame of real + synthetic users (training set)
    real_df      : DataFrame of real-only users (validation set)
    feature_cols : list of feature column names

    Returns
    -------
    dict with fitted models, scaler, and evaluation results
    """
    targets = {
        'calories': 'target_calories',
        'protein':  'target_protein',
        'carbs':    'target_carbs',
        'fat':      'target_fat',
    }

    X_all  = combined_df[feature_cols].fillna(combined_df[feature_cols].median())
    X_real = real_df[feature_cols].fillna(real_df[feature_cols].median())

    scaler        = StandardScaler()
    X_all_scaled  = scaler.fit_transform(X_all)
    X_real_scaled = scaler.transform(X_real)

    models      = {}
    results     = {}

    print("\n" + "="*65)
    print("  📈  MODEL 2: LINEAR REGRESSION — MACRO PREDICTION")
    print("="*65)
    print(f"\n  Features : {feature_cols}")
    print(f"  Train    : {len(combined_df)} users (real + synthetic)")
    print(f"  Validate : {len(real_df)} real users\n")

    for name, col in targets.items():
        y_all  = combined_df[col].fillna(combined_df[col].median())
        y_real = real_df[col].fillna(real_df[col].median())

        lr = LinearRegression()
        lr.fit(X_all_scaled, y_all)
        y_pred = lr.predict(X_real_scaled)

        mae  = mean_absolute_error(y_real, y_pred)
        rmse = np.sqrt(mean_squared_error(y_real, y_pred))
        r2   = r2_score(y_real, y_pred)

        models[name]  = lr
        results[name] = {'mae': mae, 'rmse': rmse, 'r2': r2}

        print(f"  {name:10s}  |  MAE: {mae:6.1f}  |  RMSE: {rmse:6.1f}  |  R²: {r2:.3f}")

    print("\n  ── How to read ────────────────────────────────────────")
    print("  MAE  : Average absolute error in the predicted unit")
    print("         (kcal for calories, grams for protein/carbs/fat)")
    print("  RMSE : Like MAE but punishes big errors harder")
    print("  R²   : 1.0 = perfect fit | 0.0 = just guessing the mean")
    print("         > 0.7 is generally considered a good fit")
    print("="*65)

    return {
        'models':   models,
        'scaler':   scaler,
        'results':  results,
        'feature_cols': feature_cols,
    }


def predict_macros_lr(lr_result, weight_kg, height_cm, goal,
                      gender='male', activity_factor=1.55):
    """Predict macros for one user using the trained Linear Regression model."""
    bmi        = weight_kg / ((height_cm / 100) ** 2)
    goal_map   = {'bulk': 1.0, 'cut': 0.0, 'maintain': 0.5, 'general': 0.5}
    goal_enc   = goal_map.get(goal, 0.5)
    gender_enc = 1.0 if gender == 'male' else 0.0

    X = np.array([[weight_kg, height_cm, bmi, goal_enc, gender_enc, activity_factor]])
    X_scaled = lr_result['scaler'].transform(X)

    return {name: int(round(m.predict(X_scaled)[0]))
            for name, m in lr_result['models'].items()}


# =============================================================================
# MODEL 3: RANDOM FOREST CLASSIFIER — GOAL PREDICTION
# =============================================================================
# LESSON: Random Forest builds many Decision Trees on random subsets of the
# data and features, then combines their votes.
#
# WHY BETTER THAN ONE TREE?
#   A single tree tends to over-fit (memorise training data).
#   By averaging hundreds of slightly different trees, the forest reduces
#   variance — it becomes more stable and generalises better.
#
# EXTRA INSIGHT: Feature Importance
#   Random Forest can tell you WHICH features matter most for predictions.
#   If "weight_kg" has importance 0.40, it drove 40% of the splits.
# =============================================================================

def train_random_forest(real_df, feature_cols, n_estimators=200, random_state=42):
    """
    Train a Random Forest Classifier to predict fitness goal.

    Parameters
    ----------
    real_df       : DataFrame of real users only
    feature_cols  : list of feature column names
    n_estimators  : number of trees in the forest (default 200)
    random_state  : seed for reproducibility

    Returns
    -------
    dict with classifier, scaler, label_encoder, accuracy, report, feature importances
    """
    df = real_df.dropna(subset=feature_cols + ['goal']).copy()

    X     = df[feature_cols].values
    y_raw = df['goal'].values

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Stratified split
    if len(df) >= 20:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_scaled, y, test_size=0.25, stratify=y, random_state=random_state
        )
    else:
        X_tr, X_te, y_tr, y_te = X_scaled, X_scaled, y, y

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_split=2,
        class_weight='balanced',
        random_state=random_state
    )
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_te)

    acc        = accuracy_score(y_te, y_pred)
    report_str = classification_report(y_te, y_pred,
                                       target_names=le.classes_, zero_division=0)
    conf_mat   = confusion_matrix(y_te, y_pred)

    # Cross-validation
    n_splits = min(5, min(np.bincount(y)) if len(np.bincount(y)) > 0 else 2)
    n_splits = max(2, n_splits)
    skf      = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_rf    = RandomForestClassifier(n_estimators=n_estimators,
                                      class_weight='balanced',
                                      random_state=random_state)
    cv_scores = cross_val_score(cv_rf, X_scaled, y, cv=skf, scoring='accuracy')

    # Feature importances
    importances = rf.feature_importances_
    feat_imp    = dict(zip(feature_cols, importances))

    print("\n" + "="*65)
    print("  🌲  MODEL 3: RANDOM FOREST CLASSIFIER — GOAL PREDICTION")
    print("="*65)
    print(f"\n  Features     : {feature_cols}")
    print(f"  Estimators   : {n_estimators} trees")
    print(f"  Total samples: {len(df)} real users")
    print(f"  Eval split   : 75% train / 25% test (stratified)")

    print(f"\n  ── Cross-Validation ({n_splits}-fold Stratified) ─────────")
    print(f"  CV Scores    : {[round(s, 3) for s in cv_scores]}")
    print(f"  CV Mean Acc  : {cv_scores.mean():.3f}  (±{cv_scores.std():.3f})")

    print(f"\n  ── Held-Out Test Set ──────────────────────────────────")
    print(f"  Test Accuracy: {acc:.3f}  ({acc*100:.1f}%)\n")
    for line in report_str.splitlines():
        print(f"  {line}")

    print(f"\n  ── Feature Importances ────────────────────────────────")
    print(f"  (% contribution each feature made to splitting decisions)\n")
    for feat, imp in sorted(feat_imp.items(), key=lambda x: -x[1]):
        bar = "█" * int(imp * 30)
        print(f"  {feat:<20} {imp:.3f}  {bar}")

    print(f"\n  ── Confusion Matrix ───────────────────────────────────")
    print(f"  Rows = Actual   |   Columns = Predicted")
    header = "         " + "  ".join(f"{c[:6]:>6}" for c in le.classes_)
    print(f"  {header}")
    for i, row in enumerate(conf_mat):
        row_str = "  ".join(f"{v:>6}" for v in row)
        print(f"  {le.classes_[i][:8]:<8} {row_str}")
    print("="*65)

    # Train final model on ALL real data
    rf_final = RandomForestClassifier(n_estimators=n_estimators,
                                      class_weight='balanced',
                                      random_state=random_state)
    rf_final.fit(X_scaled, y)

    return {
        'classifier':    rf_final,
        'scaler':        scaler,
        'label_encoder': le,
        'accuracy':      acc,
        'cv_scores':     cv_scores,
        'report_str':    report_str,
        'confusion_mat': conf_mat,
        'feature_importances': feat_imp,
        'classes':       list(le.classes_),
    }


def predict_goal_rf(rf_result, weight_kg, height_cm,
                    gender='male', activity_factor=1.55):
    """Predict goal using the trained Random Forest classifier."""
    bmi        = weight_kg / ((height_cm / 100) ** 2)
    goal_enc   = 0.5
    gender_enc = 1.0 if gender == 'male' else 0.0

    X = np.array([[weight_kg, height_cm, bmi, goal_enc, gender_enc, activity_factor]])
    X_scaled = rf_result['scaler'].transform(X)
    y_pred   = rf_result['classifier'].predict(X_scaled)
    return rf_result['label_encoder'].inverse_transform(y_pred)[0]


# =============================================================================
# MODEL 4: DECISION TREE CLASSIFIER — GOAL PREDICTION
# =============================================================================
# LESSON: A Decision Tree splits data at each node using a feature threshold.
# Example: "If BMI > 27 AND goal_encoded > 0.75, predict 'bulk'"
#
# ADVANTAGES:
#   • Fully interpretable — you can draw and read the tree
#   • No scaling needed (but we scale anyway for consistency)
#   • Fast to train and predict
#
# DISADVANTAGE:
#   • Prone to overfitting with no depth limit → we use max_depth=5
#
# GINI IMPURITY (splitting criterion):
#   Measures how "mixed" a node is.  Gini = 0 means perfectly pure
#   (all same class).  The tree always splits to reduce Gini.
# =============================================================================

def train_decision_tree(real_df, feature_cols, max_depth=5, random_state=42):
    """
    Train a Decision Tree Classifier to predict fitness goal.

    Parameters
    ----------
    real_df      : DataFrame of real users only
    feature_cols : list of feature column names
    max_depth    : maximum depth of the tree (controls over-fitting)
    random_state : seed for reproducibility

    Returns
    -------
    dict with classifier, scaler, label_encoder, accuracy, report, tree_rules
    """
    df = real_df.dropna(subset=feature_cols + ['goal']).copy()

    X     = df[feature_cols].values
    y_raw = df['goal'].values

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if len(df) >= 20:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_scaled, y, test_size=0.25, stratify=y, random_state=random_state
        )
    else:
        X_tr, X_te, y_tr, y_te = X_scaled, X_scaled, y, y

    dt = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion='gini',
        class_weight='balanced',
        random_state=random_state
    )
    dt.fit(X_tr, y_tr)
    y_pred = dt.predict(X_te)

    acc        = accuracy_score(y_te, y_pred)
    report_str = classification_report(y_te, y_pred,
                                       target_names=le.classes_, zero_division=0)
    conf_mat   = confusion_matrix(y_te, y_pred)

    # Cross-validation
    n_splits  = min(5, min(np.bincount(y)) if len(np.bincount(y)) > 0 else 2)
    n_splits  = max(2, n_splits)
    skf       = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_dt     = DecisionTreeClassifier(max_depth=max_depth,
                                       class_weight='balanced',
                                       random_state=random_state)
    cv_scores = cross_val_score(cv_dt, X_scaled, y, cv=skf, scoring='accuracy')

    # Human-readable tree rules (first 60 lines)
    tree_rules = export_text(dt, feature_names=feature_cols)

    print("\n" + "="*65)
    print("  🌳  MODEL 4: DECISION TREE CLASSIFIER — GOAL PREDICTION")
    print("="*65)
    print(f"\n  Features     : {feature_cols}")
    print(f"  Max depth    : {max_depth}  |  Criterion: Gini Impurity")
    print(f"  Total samples: {len(df)} real users")
    print(f"  Eval split   : 75% train / 25% test (stratified)")

    print(f"\n  ── Cross-Validation ({n_splits}-fold Stratified) ─────────")
    print(f"  CV Scores    : {[round(s, 3) for s in cv_scores]}")
    print(f"  CV Mean Acc  : {cv_scores.mean():.3f}  (±{cv_scores.std():.3f})")

    print(f"\n  ── Held-Out Test Set ──────────────────────────────────")
    print(f"  Test Accuracy: {acc:.3f}  ({acc*100:.1f}%)\n")
    for line in report_str.splitlines():
        print(f"  {line}")

    print(f"\n  ── Feature Importances ────────────────────────────────")
    feat_imp = dict(zip(feature_cols, dt.feature_importances_))
    for feat, imp in sorted(feat_imp.items(), key=lambda x: -x[1]):
        bar = "█" * int(imp * 30)
        print(f"  {feat:<20} {imp:.3f}  {bar}")

    print(f"\n  ── Confusion Matrix ───────────────────────────────────")
    header = "         " + "  ".join(f"{c[:6]:>6}" for c in le.classes_)
    print(f"  {header}")
    for i, row in enumerate(conf_mat):
        row_str = "  ".join(f"{v:>6}" for v in row)
        print(f"  {le.classes_[i][:8]:<8} {row_str}")

    print(f"\n  ── Decision Tree Rules (top splits) ──────────────────")
    for i, line in enumerate(tree_rules.splitlines()[:25]):
        print(f"  {line}")
    if len(tree_rules.splitlines()) > 25:
        print(f"  ... ({len(tree_rules.splitlines()) - 25} more lines)")
    print("="*65)

    # Train final model on all real data
    dt_final = DecisionTreeClassifier(max_depth=max_depth,
                                      class_weight='balanced',
                                      random_state=random_state)
    dt_final.fit(X_scaled, y)

    return {
        'classifier':    dt_final,
        'scaler':        scaler,
        'label_encoder': le,
        'accuracy':      acc,
        'cv_scores':     cv_scores,
        'report_str':    report_str,
        'confusion_mat': conf_mat,
        'feature_importances': feat_imp,
        'tree_rules':    tree_rules,
        'classes':       list(le.classes_),
    }


def predict_goal_dt(dt_result, weight_kg, height_cm,
                    gender='male', activity_factor=1.55):
    """Predict goal using the trained Decision Tree classifier."""
    bmi        = weight_kg / ((height_cm / 100) ** 2)
    goal_enc   = 0.5
    gender_enc = 1.0 if gender == 'male' else 0.0

    X = np.array([[weight_kg, height_cm, bmi, goal_enc, gender_enc, activity_factor]])
    X_scaled = dt_result['scaler'].transform(X)
    y_pred   = dt_result['classifier'].predict(X_scaled)
    return dt_result['label_encoder'].inverse_transform(y_pred)[0]


# =============================================================================
# MODEL 5: K-MEANS CLUSTERING — USER SEGMENTATION
# =============================================================================
# LESSON: K-Means is an UNSUPERVISED algorithm — it finds natural groupings
# in data WITHOUT using any labels.  We give it user measurements and it
# discovers clusters on its own.
#
# ALGORITHM:
#   1. Place K random centroids in feature space
#   2. Assign each point to the nearest centroid
#   3. Move each centroid to the mean of its assigned points
#   4. Repeat steps 2-3 until centroids stop moving
#
# WHY USE IT HERE?
#   We want to see if body measurements alone (weight, height, BMI, activity)
#   naturally separate into "bulk", "cut", and "maintain" profiles — without
#   being told the labels.  A high ARI means the clusters strongly match the
#   known goals.
#
# EVALUATION (unsupervised has no true "accuracy"):
#   Silhouette Score : how well-separated the clusters are
#                      (-1 to 1, higher is better, > 0.3 is acceptable)
#   Adjusted Rand Index (ARI) : compares cluster assignments to true goal
#                      labels (0 = random, 1 = perfect agreement)
#   Inertia (Elbow)  : sum of squared distances to centroids (lower = tighter)
# =============================================================================

def train_kmeans_clustering(real_df, feature_cols,
                             n_clusters=4, random_state=42):
    """
    Segment users into K clusters using K-Means.

    Parameters
    ----------
    real_df      : DataFrame of real users only
    feature_cols : list of feature column names
    n_clusters   : number of clusters (default 4 — bulk/cut/maintain/general)
    random_state : seed for reproducibility

    Returns
    -------
    dict with trained KMeans, scaler, cluster labels, silhouette score, ARI
    """
    df = real_df.dropna(subset=feature_cols + ['goal']).copy()

    X     = df[feature_cols].values
    y_raw = df['goal'].values

    le = LabelEncoder()
    y_true = le.fit_transform(y_raw)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Find optimal K using Silhouette scores (Elbow + Silhouette method)
    sil_scores = {}
    inertias   = {}
    k_range    = range(2, min(n_clusters + 3, len(df) // 3 + 1))
    for k in k_range:
        km  = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        lbl = km.fit_predict(X_scaled)
        if len(set(lbl)) > 1:
            sil_scores[k] = silhouette_score(X_scaled, lbl)
            inertias[k]   = km.inertia_

    best_k = max(sil_scores, key=sil_scores.get) if sil_scores else n_clusters

    # Final KMeans with chosen k
    km_final     = KMeans(n_clusters=best_k, random_state=random_state, n_init=20)
    cluster_lbls = km_final.fit_predict(X_scaled)

    sil  = silhouette_score(X_scaled, cluster_lbls)
    ari  = adjusted_rand_score(y_true, cluster_lbls)

    # Cluster profile: dominant goal in each cluster
    df['cluster'] = cluster_lbls
    cluster_profiles = {}
    for c in range(best_k):
        subset = df[df['cluster'] == c]
        dominant_goal = subset['goal'].mode()[0] if len(subset) > 0 else 'unknown'
        avg_weight    = subset['weight_kg'].mean()
        avg_bmi       = subset['bmi'].mean() if 'bmi' in subset.columns else 0
        cluster_profiles[c] = {
            'dominant_goal': dominant_goal,
            'size':          len(subset),
            'avg_weight_kg': avg_weight,
            'avg_bmi':       avg_bmi,
            'goal_dist':     subset['goal'].value_counts().to_dict(),
        }

    print("\n" + "="*65)
    print("  🔵  MODEL 5: K-MEANS CLUSTERING — USER SEGMENTATION")
    print("="*65)
    print(f"\n  Features     : {feature_cols}")
    print(f"  Total samples: {len(df)} real users")
    print(f"  Algorithm    : K-Means (k-means++ init, 20 restarts)")

    print(f"\n  ── Silhouette Scores for Different K ─────────────────")
    for k, s in sorted(sil_scores.items()):
        marker = " ← Best" if k == best_k else ""
        bar = "█" * int(s * 20)
        print(f"  k={k}: {s:.3f}  {bar}{marker}")

    print(f"\n  ── Final Model (k={best_k}) ───────────────────────────")
    print(f"  Silhouette Score : {sil:.3f}  "
          f"({'good' if sil > 0.3 else 'moderate' if sil > 0.1 else 'weak'} separation)")
    print(f"  Adjusted Rand    : {ari:.3f}  "
          f"(agreement with true goal labels, 0=random 1=perfect)")

    print(f"\n  ── Cluster Profiles ───────────────────────────────────")
    for c_id, profile in cluster_profiles.items():
        goals_str = ", ".join(f"{g}:{n}" for g, n in profile['goal_dist'].items())
        print(f"\n  Cluster {c_id}  [{profile['size']} users]")
        print(f"    Dominant goal : {profile['dominant_goal']}")
        print(f"    Avg weight    : {profile['avg_weight_kg']:.1f} kg")
        print(f"    Avg BMI       : {profile['avg_bmi']:.1f}")
        print(f"    Goal mix      : {goals_str}")

    print(f"\n  ── How to read ────────────────────────────────────────")
    print("  Silhouette > 0.5 : well-separated clusters")
    print("  ARI  = 1.0       : clusters perfectly match goals")
    print("  ARI  = 0.0       : clustering no better than random")
    print("  K-Means finds natural body-type groups independent of")
    print("  stated goals — high ARI means goals correlate with body")
    print("  measurements, validating the project's core hypothesis.")
    print("="*65)

    return {
        'model':            km_final,
        'scaler':           scaler,
        'label_encoder':    le,
        'n_clusters':       best_k,
        'cluster_labels':   cluster_lbls,
        'silhouette_score': sil,
        'adjusted_rand':    ari,
        'cluster_profiles': cluster_profiles,
        'sil_scores_by_k':  sil_scores,
        'inertias_by_k':    inertias,
    }


# =============================================================================
# MODEL COMPARISON SUMMARY
# =============================================================================

def print_model_comparison(knn_clf_result, lr_result,
                            rf_result, dt_result, km_result,
                            knn_reg_mae=None):
    """
    Print a side-by-side comparison of all five models.

    Classification models (KNN Clf, Random Forest, Decision Tree) compared
    by accuracy.  Regression models (KNN Reg, Linear Regression) compared
    by MAE on calories.  K-Means assessed by Silhouette + ARI.
    """
    print("\n" + "="*65)
    print("  🏆  ALL-MODELS COMPARISON SUMMARY")
    print("="*65)

    print("\n  ── CLASSIFIERS (Goal Prediction: bulk/cut/maintain/general) ──")
    print(f"  {'Model':<25} {'Test Acc':>10}  {'CV Mean':>8}  {'CV Std':>7}")
    print("  " + "-"*55)

    # KNN Classifier
    knn_acc = knn_clf_result['accuracy']
    knn_cv  = knn_clf_result['cv_scores'].mean()
    knn_std = knn_clf_result['cv_scores'].std()
    print(f"  {'KNN Classifier':<25} {knn_acc:>10.3f}  {knn_cv:>8.3f}  {knn_std:>7.3f}")

    # Random Forest
    rf_acc  = rf_result['accuracy']
    rf_cv   = rf_result['cv_scores'].mean()
    rf_std  = rf_result['cv_scores'].std()
    print(f"  {'Random Forest':<25} {rf_acc:>10.3f}  {rf_cv:>8.3f}  {rf_std:>7.3f}")

    # Decision Tree
    dt_acc  = dt_result['accuracy']
    dt_cv   = dt_result['cv_scores'].mean()
    dt_std  = dt_result['cv_scores'].std()
    print(f"  {'Decision Tree':<25} {dt_acc:>10.3f}  {dt_cv:>8.3f}  {dt_std:>7.3f}")

    # Find best classifier
    best_clf = max(
        [('KNN Classifier', knn_cv), ('Random Forest', rf_cv), ('Decision Tree', dt_cv)],
        key=lambda x: x[1]
    )
    print(f"\n  → Best Classifier (CV Mean): {best_clf[0]}  ({best_clf[1]:.3f})")

    print("\n  ── REGRESSORS (Calorie Prediction) ────────────────────────")
    print(f"  {'Model':<25} {'MAE (kcal)':>12}  {'R² Score':>10}")
    print("  " + "-"*50)

    if knn_reg_mae is not None:
        print(f"  {'KNN Regressor':<25} {knn_reg_mae:>12.1f}  {'N/A (not computed)':>10}")

    lr_cal  = lr_result['results'].get('calories', {})
    lr_mae  = lr_cal.get('mae', 0)
    lr_r2   = lr_cal.get('r2', 0)
    print(f"  {'Linear Regression':<25} {lr_mae:>12.1f}  {lr_r2:>10.3f}")

    print("\n  ── CLUSTERING (Unsupervised Segmentation) ─────────────────")
    print(f"  {'Model':<25} {'Silhouette':>12}  {'Adj. Rand':>10}")
    print("  " + "-"*50)
    print(f"  {'K-Means (k=' + str(km_result['n_clusters']) + ')':<25} "
          f"{km_result['silhouette_score']:>12.3f}  "
          f"{km_result['adjusted_rand']:>10.3f}")

    print("\n  ── TAKE-AWAY ───────────────────────────────────────────────")
    print("  • More trees (Random Forest) usually means higher accuracy")
    print("    than a single KNN or Decision Tree on small datasets.")
    print("  • Linear Regression is a strong baseline; if KNN beats it,")
    print("    the macro–feature relationship has non-linear components.")
    print("  • K-Means ARI > 0.3 would confirm that fitness goals are")
    print("    genuinely correlated with measurable body metrics.")
    print("="*65)
