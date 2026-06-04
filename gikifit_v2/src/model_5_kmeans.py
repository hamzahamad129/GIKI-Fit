# =============================================================================
# FILE: model_5_kmeans.py
# MODEL: K-Means Clustering (Unsupervised User Segmentation)
# DS211 — GIKI-Fit Nutrition Optimizer
#
# WHAT IT DOES:
#   Groups users into clusters based on body measurements WITHOUT using
#   goal labels.  Then checks whether those natural clusters match the
#   stated goals (bulk / cut / maintain / general).
#
# WHY K-MEANS?
#   The previous four models are all supervised (they learn from labels).
#   K-Means is UNSUPERVISED — it discovers structure on its own.
#   If the clusters strongly match the stated goals, it means body
#   measurements genuinely encode fitness intent — validating the
#   project's core assumption.
#
# ALGORITHM:
#   1. Randomly initialise K centroids
#   2. Assign every user to the nearest centroid (Euclidean distance)
#   3. Recompute each centroid as the mean of its assigned users
#   4. Repeat 2–3 until centroids don't move (convergence)
#   We use k-means++ initialisation to get better starting centroids.
#
# FINDING OPTIMAL K — ELBOW + SILHOUETTE METHOD:
#   • Inertia (Elbow) : total within-cluster sum of squares.
#     Plot inertia vs k; pick the "elbow" where the drop slows.
#   • Silhouette Score: measures how similar a point is to its own
#     cluster vs the next-nearest cluster.
#     Range −1 to 1; higher is better.  Above 0.3 is acceptable.
#
# ACCURACY METRICS (unsupervised has no direct "accuracy"):
#   Silhouette Score  — cluster separation quality  (0–1, higher better)
#   Adjusted Rand     — alignment with known goal labels (0=random, 1=perfect)
#   Cluster Purity    — % of the dominant class in each cluster
# =============================================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.cluster       import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics       import silhouette_score, adjusted_rand_score

from preprocess import load_food_data, load_user_data
from knn_model  import generate_synthetic_users, prepare_knn_features


# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(__file__), '..', 'data')
FOOD_FILE = os.path.join(DATA_DIR, 'master_food.csv')
USER_FILE = os.path.join(DATA_DIR, 'survey.xlsx')


# =============================================================================
# TRAINING FUNCTION
# =============================================================================

def train_kmeans(real_df, feature_cols,
                 n_clusters=4, random_state=42):
    """
    Segment users into K clusters using K-Means.

    Parameters
    ----------
    real_df      : DataFrame of real users only
    feature_cols : list of feature column names
    n_clusters   : target number of clusters (auto-tuned with silhouette)
    random_state : seed for reproducibility

    Returns
    -------
    dict with model, scaler, label_encoder, cluster labels,
    silhouette score, adjusted rand index, and cluster profiles
    """
    df = real_df.dropna(subset=feature_cols + ['goal']).copy()

    # We also need BMI if not already there
    if 'bmi' not in df.columns:
        df['bmi'] = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)

    X     = df[feature_cols].values
    y_raw = df['goal'].values

    le     = LabelEncoder()
    y_true = le.fit_transform(y_raw)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Find best k via Silhouette ──────────────────────────────────
    max_k       = min(n_clusters + 3, len(df) // 3 + 1)
    sil_scores  = {}
    inertias    = {}

    for k in range(2, max(3, max_k)):
        km  = KMeans(n_clusters=k, init='k-means++',
                     random_state=random_state, n_init=10)
        lbl = km.fit_predict(X_scaled)
        if len(set(lbl)) > 1:
            sil_scores[k] = silhouette_score(X_scaled, lbl)
            inertias[k]   = km.inertia_

    best_k = max(sil_scores, key=sil_scores.get) if sil_scores else n_clusters

    # ── Final model ─────────────────────────────────────────────────
    km_final     = KMeans(n_clusters=best_k, init='k-means++',
                          random_state=random_state, n_init=20)
    cluster_lbls = km_final.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, cluster_lbls)
    ari = adjusted_rand_score(y_true, cluster_lbls)

    # Cluster profiles
    df = df.copy()
    df['cluster'] = cluster_lbls
    cluster_profiles = {}
    for c in range(best_k):
        sub = df[df['cluster'] == c]
        dominant  = sub['goal'].mode()[0] if len(sub) > 0 else 'unknown'
        purity    = (sub['goal'] == dominant).mean()
        cluster_profiles[c] = {
            'size':           len(sub),
            'dominant_goal':  dominant,
            'purity':         purity,
            'avg_weight_kg':  sub['weight_kg'].mean(),
            'avg_bmi':        sub['bmi'].mean() if 'bmi' in sub.columns else 0,
            'goal_dist':      sub['goal'].value_counts().to_dict(),
        }

    # ── Print report ───────────────────────────────────────────────
    print("\n" + "="*65)
    print("  🔵  MODEL 5: K-MEANS CLUSTERING — USER SEGMENTATION")
    print("="*65)
    print(f"  Features     : {feature_cols}")
    print(f"  Samples      : {len(df)} real users")
    print(f"  Init method  : k-means++  |  n_init=20")
    print()

    print(f"  ── Silhouette Score vs k ──────────────────────────────")
    for k, s in sorted(sil_scores.items()):
        marker = " ← chosen" if k == best_k else ""
        bar    = "█" * int(s * 25)
        print(f"  k={k}:  {s:.3f}  {bar}{marker}")

    print(f"\n  ── Final Model (k={best_k}) ────────────────────────────")
    print(f"  Silhouette Score : {sil:.3f}  "
          f"({'good' if sil > 0.3 else 'moderate' if sil > 0.1 else 'weak'})")
    print(f"  Adjusted Rand    : {ari:.3f}  "
          f"({'strong' if ari > 0.4 else 'moderate' if ari > 0.2 else 'low'} "
          f"agreement with goal labels)")

    print(f"\n  ── Cluster Profiles ───────────────────────────────────")
    for c_id, p in cluster_profiles.items():
        goals_str = ", ".join(f"{g}:{n}" for g, n in p['goal_dist'].items())
        print(f"\n  Cluster {c_id}  [{p['size']} users]")
        print(f"    Dominant goal : {p['dominant_goal']}  "
              f"(purity {p['purity']*100:.0f}%)")
        print(f"    Avg weight    : {p['avg_weight_kg']:.1f} kg  |  "
              f"Avg BMI: {p['avg_bmi']:.1f}")
        print(f"    Goal mix      : {goals_str}")

    print(f"\n  ── How to read ────────────────────────────────────────")
    print("  Silhouette > 0.5  → clusters are well-separated")
    print("  ARI near 1.0      → K-Means clusters match stated goals")
    print("  ARI near 0.0      → body measurements don't predict goals")
    print("  High purity       → each cluster dominated by one goal class")
    print("  K-Means validates: do users' bodies reflect their goals?")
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


def predict_cluster(km_result, weight_kg, height_cm,
                    gender='male', activity_factor=1.55):
    """Assign a new user to a cluster using the trained K-Means model."""
    bmi        = weight_kg / ((height_cm / 100) ** 2)
    gender_enc = 1.0 if gender == 'male' else 0.0
    X          = np.array([[weight_kg, height_cm, bmi,
                             0.5, gender_enc, activity_factor]])
    X_scaled   = km_result['scaler'].transform(X)
    cluster_id = km_result['model'].predict(X_scaled)[0]
    profile    = km_result['cluster_profiles'].get(cluster_id, {})
    return cluster_id, profile.get('dominant_goal', 'unknown')


# =============================================================================
# STANDALONE ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    from datetime import datetime
    from preprocess import (MESS_TIME_SLOTS, DAY_ALIASES, get_current_slot,
                             calculate_tdee, calculate_macro_targets)
    from recommender    import create_meal_plan, print_meal_plan
    from budget_planner import create_budget_meal_plan, print_budget_meal_plan

    print("="*65)
    print("  🏋️  GIKI-FIT  |  Model 5: K-Means Clustering")
    print("="*65)

    food_df = load_food_data(FOOD_FILE)
    user_df = load_user_data(USER_FILE)

    combined_df, real_df      = generate_synthetic_users(user_df, n_synthetic=500)
    combined_df, feature_cols = prepare_knn_features(combined_df)
    real_df, _                = prepare_knn_features(real_df)

    km_result = train_kmeans(real_df, feature_cols)

    # ── Interactive mode ───────────────────────────────────────────────
    now          = datetime.now()
    current_day  = now.strftime('%A')
    current_hour = now.hour
    open_slot    = get_current_slot(current_hour)

    print("\n" + "="*65)
    print("  INTERACTIVE MODE -- Enter your own details")
    print("="*65)
    print(f"\nCurrent time: {now.strftime('%H:%M')} on {current_day}")
    if open_slot:
        w = MESS_TIME_SLOTS[open_slot]
        print(f"   Mess slot open: {open_slot}  ({w['start']:02d}:00-{w['end']:02d}:00)")
    else:
        next_slots = {s: w for s, w in MESS_TIME_SLOTS.items() if w['start'] > current_hour}
        if next_slots:
            ns = min(next_slots, key=lambda s: next_slots[s]['start'])
            print(f"   No Mess slot open. Next: {ns} at {MESS_TIME_SLOTS[ns]['start']:02d}:00")
        else:
            print("   No more Mess slots today.")

    try:
        print("\nEnter your details:")
        weight = float(input("  Weight (kg)            : "))
        height = float(input("  Height (cm)            : "))
        goal   = input("  Goal (bulk/cut/maintain): ").strip().lower()
        gender = input("  Gender (male/female)   : ").strip().lower()
        meals  = int(input("  Meals per day (2 or 3) : ").strip())

        if goal   not in ['bulk', 'cut', 'maintain', 'general']: goal   = 'general'
        if gender not in ['male', 'female']:                      gender = 'male'
        if meals  not in [2, 3]:                                  meals  = 3

        day_override = input(
            f"\n  Override day? (Enter for today = {current_day}): "
        ).strip()
        if day_override and day_override.lower() in DAY_ALIASES:
            current_day = DAY_ALIASES[day_override.lower()]

        hour_override = input(
            f"  Override hour 0-23? (Enter for now = {current_hour:02d}:xx): "
        ).strip()
        if hour_override.isdigit():
            current_hour = int(hour_override)
            open_slot    = get_current_slot(current_hour)
            print(f"  -> Simulating {current_day} at {current_hour:02d}:xx"
                  f"  | Mess slot: {open_slot or 'NONE'}")

        # K-Means assigns user to a cluster and suggests a goal
        cluster_id, cluster_goal = predict_cluster(km_result, weight, height, gender)
        profile = km_result['cluster_profiles'].get(cluster_id, {})
        print(f"\n  K-Means assigned you to Cluster {cluster_id}")
        print(f"  Cluster dominant goal : '{cluster_goal}'  "
              f"(purity {profile.get('purity', 0)*100:.0f}%)")
        print(f"  You entered goal      : '{goal}'")
        if cluster_goal != goal:
            print(f"     (Using your entered goal: {goal})")

        tdee   = calculate_tdee(weight, height, gender)
        m_dict = calculate_macro_targets(tdee, goal)
        macros = {
            'calories': m_dict['target_calories'],
            'protein':  m_dict['protein_g'],
            'carbs':    m_dict['carbs_g'],
            'fat':      m_dict['fat_g'],
        }

        print("\n  Predicted Macros (TDEE-based, goal-adjusted):")
        for macro, val in macros.items():
            unit = 'kcal' if macro == 'calories' else 'g'
            print(f"     {macro:10s}: {val} {unit}")

        budget_input = input("\n  Daily food budget in PKR (Enter to skip): ").strip()
        if budget_input:
            try:
                daily_budget = float(budget_input)
                if daily_budget <= 0:
                    raise ValueError("must be positive")
                meal_plan, summary, budget_info = create_budget_meal_plan(
                    food_df, macros, goal,
                    daily_budget_pkr=daily_budget, n_meals=meals,
                    current_day=current_day, current_hour=current_hour,
                )
                print_budget_meal_plan(meal_plan, summary, budget_info,
                                       {'goal': goal, 'weight': weight})
            except ValueError as e:
                print(f"\n  Invalid budget ({e}). Showing standard plan.")
                meal_plan, summary = create_meal_plan(
                    food_df, macros, goal, n_meals=meals,
                    current_day=current_day, current_hour=current_hour)
                print_meal_plan(meal_plan, summary, {'goal': goal, 'weight': weight})
        else:
            meal_plan, summary = create_meal_plan(
                food_df, macros, goal, n_meals=meals,
                current_day=current_day, current_hour=current_hour)
            print_meal_plan(meal_plan, summary, {'goal': goal, 'weight': weight})

    except (KeyboardInterrupt, EOFError):
        print("\n(Skipping interactive mode)")

    print("\n Model 5 (K-Means) complete!")