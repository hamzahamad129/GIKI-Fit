# =============================================================================
# FILE: model_4_decision_tree.py
# MODEL: Decision Tree Classifier (Goal Prediction)
# DS211 — GIKI-Fit Nutrition Optimizer
#
# WHAT IT DOES:
#   Classifies a user's fitness goal (bulk / cut / maintain / general)
#   from their physical measurements.
#
# WHY DECISION TREE?
#   Decision Trees are the most interpretable ML model — you can trace
#   every prediction back to a human-readable rule.
#   Example:  "If BMI > 27.5 → go left → If goal_encoded > 0.75 → BULK"
#   This makes them excellent for explaining to a panel during a viva.
#
# ALGORITHM:
#   At each node, find the feature + threshold that best reduces Gini Impurity.
#   Gini Impurity = 0 means all samples in that node belong to the same class.
#   Split repeatedly until max_depth is reached or a node is pure.
#
# OVER-FITTING CONTROL:
#   Without max_depth, the tree memorises every training sample (100% train
#   accuracy, poor test accuracy).  max_depth=5 is a good balance.
#
# ACCURACY METRICS:
#   Accuracy     — % correctly predicted
#   Precision    — of predicted "bulk", how many are really "bulk"?
#   Recall       — of real "bulk" users, how many did we catch?
#   F1-score     — harmonic mean of precision & recall
#   CV Mean Acc  — cross-validated accuracy
#   Tree Rules   — printed in plain English for viva explanation
# =============================================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.tree            import DecisionTreeClassifier, export_text
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics         import (classification_report, confusion_matrix,
                                     accuracy_score)

from preprocess import load_food_data, load_user_data
from knn_model  import generate_synthetic_users, prepare_knn_features


# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(__file__), '..', 'data')
FOOD_FILE = os.path.join(DATA_DIR, 'master_food.csv')
USER_FILE = os.path.join(DATA_DIR, 'survey.xlsx')


# =============================================================================
# TRAINING FUNCTION
# =============================================================================

def train_decision_tree(real_df, feature_cols,
                        max_depth=5, random_state=42):
    """
    Train a Decision Tree Classifier to predict fitness goal.

    Parameters
    ----------
    real_df      : DataFrame of real users only
    feature_cols : list of feature column names
    max_depth    : maximum tree depth (controls over-fitting)
    random_state : seed for reproducibility

    Returns
    -------
    dict with fitted classifier, scaler, label_encoder, accuracy,
    cv_scores, classification report, confusion matrix, tree rules
    """
    df = real_df.dropna(subset=feature_cols + ['goal']).copy()

    X     = df[feature_cols].values
    y_raw = df['goal'].values

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 75/25 stratified split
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
    report_str = classification_report(
        y_te, y_pred, target_names=le.classes_, zero_division=0
    )
    conf_mat   = confusion_matrix(y_te, y_pred)

    # Stratified cross-validation
    n_splits  = max(2, min(5, int(np.bincount(y).min())))
    skf       = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                random_state=random_state)
    cv_scores = cross_val_score(
        DecisionTreeClassifier(max_depth=max_depth,
                               class_weight='balanced',
                               random_state=random_state),
        X_scaled, y, cv=skf, scoring='accuracy'
    )

    feat_imp   = dict(zip(feature_cols, dt.feature_importances_))
    tree_rules = export_text(dt, feature_names=feature_cols)

    # ── Print report ───────────────────────────────────────────────
    print("\n" + "="*65)
    print("  🌳  MODEL 4: DECISION TREE CLASSIFIER — GOAL PREDICTION")
    print("="*65)
    print(f"  Max depth    : {max_depth}  |  Criterion: Gini Impurity")
    print(f"  Samples      : {len(df)} real users")
    print(f"  Eval split   : 75% train / 25% test (stratified)")
    print()

    print(f"  ── {n_splits}-Fold Stratified Cross-Validation ─────────────")
    print(f"  CV Scores    : {[round(s, 3) for s in cv_scores]}")
    print(f"  CV Mean Acc  : {cv_scores.mean():.3f}  (±{cv_scores.std():.3f})")
    print()

    print(f"  ── Held-Out Test Accuracy : {acc:.3f}  ({acc*100:.1f}%) ─────")
    print()
    for line in report_str.splitlines():
        print(f"  {line}")

    print(f"\n  ── Feature Importances ────────────────────────────────")
    for feat, imp in sorted(feat_imp.items(), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"  {feat:<20} {imp:.3f}  {bar}")

    print(f"\n  ── Confusion Matrix ───────────────────────────────────")
    print(f"  Rows = Actual   |   Columns = Predicted")
    header = "         " + "  ".join(f"{c[:6]:>6}" for c in le.classes_)
    print(f"  {header}")
    for i, row in enumerate(conf_mat):
        row_str = "  ".join(f"{v:>6}" for v in row)
        print(f"  {le.classes_[i][:8]:<8} {row_str}")

    print(f"\n  ── Decision Tree Rules (first 30 lines) ───────────────")
    for line in tree_rules.splitlines()[:30]:
        print(f"  {line}")
    extra = len(tree_rules.splitlines()) - 30
    if extra > 0:
        print(f"  ... ({extra} more lines)")
    print("="*65)

    # Retrain on ALL real data
    dt_final = DecisionTreeClassifier(
        max_depth=max_depth, class_weight='balanced',
        random_state=random_state
    )
    dt_final.fit(X_scaled, y)

    return {
        'classifier':          dt_final,
        'scaler':              scaler,
        'label_encoder':       le,
        'accuracy':            acc,
        'cv_scores':           cv_scores,
        'report_str':          report_str,
        'confusion_mat':       conf_mat,
        'feature_importances': feat_imp,
        'tree_rules':          tree_rules,
        'classes':             list(le.classes_),
    }


def predict_goal_dt(dt_result, weight_kg, height_cm,
                    gender='male', activity_factor=1.55):
    """Predict fitness goal using the trained Decision Tree."""
    bmi        = weight_kg / ((height_cm / 100) ** 2)
    gender_enc = 1.0 if gender == 'male' else 0.0
    X          = np.array([[weight_kg, height_cm, bmi,
                             0.5, gender_enc, activity_factor]])
    X_scaled   = dt_result['scaler'].transform(X)
    y_pred     = dt_result['classifier'].predict(X_scaled)
    return dt_result['label_encoder'].inverse_transform(y_pred)[0]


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
    print("  🏋️  GIKI-FIT  |  Model 4: Decision Tree Classifier")
    print("="*65)

    food_df = load_food_data(FOOD_FILE)
    user_df = load_user_data(USER_FILE)

    combined_df, real_df      = generate_synthetic_users(user_df, n_synthetic=500)
    combined_df, feature_cols = prepare_knn_features(combined_df)
    real_df, _                = prepare_knn_features(real_df)

    dt_result = train_decision_tree(real_df, feature_cols)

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

        # Use Decision Tree predicted goal + TDEE-based macros
        predicted_goal = predict_goal_dt(dt_result, weight, height, gender)
        print(f"\n  DT Classifier suggests goal: '{predicted_goal}' "
              f"(you entered: '{goal}')")
        if predicted_goal != goal:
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

    print("\n Model 4 (Decision Tree) complete!")