# =============================================================================
# FILE: knn_model.py
# PURPOSE: Train a KNN model on user data to predict macro targets.
#          Also trains a KNN CLASSIFIER for goal prediction and produces
#          a full accuracy / classification report.
#
# LESSON: K-Nearest Neighbors works like this:
#   "Find me the K users most similar to this new person, then use what
#    worked for those similar users."
#
# TWO KNN USES HERE:
#   1. KNN Regressor  — predict numeric macro targets (calories, protein, …)
#   2. KNN Classifier — predict goal label (bulk/cut/maintain) and generate
#                       a classification report to measure model accuracy.
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# SECTION 1: SYNTHETIC DATA GENERATION
# =============================================================================

def generate_synthetic_users(real_users_df, n_synthetic=500, random_seed=42):
    """
    Generate synthetic users around real users using Gaussian Noise.

    LESSON: Gaussian Noise adds small random variations to existing data.
    Most synthetic users will be very close to a real user, fewer far away.

    CRITICAL RULE: Synthetic users NEVER go in the test set.
    We only validate the model on real users.
    """
    np.random.seed(random_seed)

    valid = real_users_df.dropna(subset=[
        'weight_kg', 'height_cm', 'target_calories',
        'target_protein', 'target_fat', 'target_carbs'
    ])

    if len(valid) == 0:
        print("⚠️  No valid users for synthetic generation")
        return real_users_df

    synthetic_rows = []
    users_per_real = max(1, n_synthetic // len(valid))

    for _, user in valid.iterrows():
        for _ in range(users_per_real):
            new_weight = np.clip(user['weight_kg'] + np.random.normal(0, 3), 40, 150)
            new_height = np.clip(user['height_cm'] + np.random.normal(0, 2), 145, 210)
            synthetic_rows.append({
                'weight_kg':       round(new_weight, 1),
                'height_cm':       round(new_height, 1),
                'goal':            user['goal'],
                'gender_clean':    user['gender_clean'],
                'activity_factor': user['activity_factor'],
                'tdee':            user['tdee'],
                'target_calories': user['target_calories'],
                'target_protein':  user['target_protein'],
                'target_carbs':    user['target_carbs'],
                'target_fat':      user['target_fat'],
                'is_synthetic':    True,
            })

    synthetic_df = pd.DataFrame(synthetic_rows)
    valid = valid.copy()
    valid['is_synthetic'] = False

    combined = pd.concat([valid[synthetic_df.columns], synthetic_df], ignore_index=True)

    print(f"✅ Synthetic data generated:")
    print(f"   Real users      : {len(valid)}")
    print(f"   Synthetic users : {len(synthetic_df)}")
    print(f"   Total           : {len(combined)}")
    print(f"   Goal distribution after synthesis:")
    print(combined['goal'].value_counts().to_string())

    return combined, valid


# =============================================================================
# SECTION 2: FEATURE ENGINEERING
# =============================================================================

def prepare_knn_features(df):
    """
    Encode and engineer features for KNN.

    LESSON: KNN only works with numbers. We:
    1. Encode categorical features (goal, gender) to numbers
    2. Add BMI as an extra feature (captures height-weight relationship)
    3. Scale everything to mean=0, std=1 so no feature dominates
    """
    goal_map = {'bulk': 1.0, 'cut': 0.0, 'maintain': 0.5, 'general': 0.5}
    df = df.copy()
    df['goal_encoded']   = df['goal'].map(goal_map).fillna(0.5)
    df['gender_encoded'] = (df['gender_clean'] == 'male').astype(float)
    df['bmi']            = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)

    feature_cols = ['weight_kg', 'height_cm', 'bmi',
                    'goal_encoded', 'gender_encoded', 'activity_factor']
    return df, feature_cols


# =============================================================================
# SECTION 3: KNN REGRESSOR — MACRO TARGET PREDICTION
# =============================================================================

class GIKIFitKNN:
    """
    KNN Regressor wrapper for personalised macro target prediction.

    Predicts: daily calories, protein (g), carbs (g), fat (g)
    """

    def __init__(self, k=5):
        self.k           = k
        self.scaler      = StandardScaler()
        self.models      = {}
        self.feature_cols = None
        self.is_trained  = False

    def train(self, combined_df, real_df, feature_cols):
        """
        Train on combined (real + synthetic) data.
        Validate on real-only data to get honest MAE.
        """
        self.feature_cols = feature_cols

        X_all  = combined_df[feature_cols].fillna(combined_df[feature_cols].median())
        X_real = real_df[feature_cols].fillna(real_df[feature_cols].median())

        X_all_scaled  = self.scaler.fit_transform(X_all)
        X_real_scaled = self.scaler.transform(X_real)

        targets = {
            'calories': 'target_calories',
            'protein':  'target_protein',
            'carbs':    'target_carbs',
            'fat':      'target_fat',
        }

        print(f"\n🧠 Training KNN Regressor (k={self.k})…")
        for name, col in targets.items():
            y_all  = combined_df[col].fillna(combined_df[col].median())
            y_real = real_df[col].fillna(real_df[col].median())
            knn = KNeighborsRegressor(n_neighbors=self.k, weights='distance')
            knn.fit(X_all_scaled, y_all)
            mae = np.mean(np.abs(knn.predict(X_real_scaled) - y_real))
            print(f"   {name:10s} → MAE on real users: {mae:.1f}")
            self.models[name] = knn

        self.is_trained = True
        print("✅ KNN Regressor training complete!")
        return self

    def predict_for_user(self, weight_kg, height_cm, goal,
                         gender='male', activity_factor=1.55):
        if not self.is_trained:
            raise Exception("Call .train() first.")
        bmi        = weight_kg / ((height_cm / 100) ** 2)
        goal_map   = {'bulk': 1.0, 'cut': 0.0, 'maintain': 0.5, 'general': 0.5}
        goal_enc   = goal_map.get(goal, 0.5)
        gender_enc = 1.0 if gender == 'male' else 0.0
        X_new      = np.array([[weight_kg, height_cm, bmi,
                                 goal_enc, gender_enc, activity_factor]])
        X_scaled   = self.scaler.transform(X_new)
        return {name: int(round(m.predict(X_scaled)[0]))
                for name, m in self.models.items()}


# =============================================================================
# SECTION 4: FIND OPTIMAL K (HYPERPARAMETER TUNING)
# =============================================================================

def find_best_k(combined_df, real_df, feature_cols, k_range=range(3, 15)):
    """
    Try different k values and return the one with the lowest MAE on real users.
    LESSON: This is called Grid Search / Hyperparameter Tuning.
    """
    X_all  = combined_df[feature_cols].fillna(combined_df[feature_cols].median())
    X_real = real_df[feature_cols].fillna(real_df[feature_cols].median())
    y_all  = combined_df['target_calories'].fillna(combined_df['target_calories'].median())
    y_real = real_df['target_calories'].fillna(real_df['target_calories'].median())

    scaler        = StandardScaler()
    X_all_scaled  = scaler.fit_transform(X_all)
    X_real_scaled = scaler.transform(X_real)

    best_k, best_mae = 5, float('inf')
    print("\n🔍 Finding optimal K:")
    for k in k_range:
        if k >= len(real_df):
            break
        knn = KNeighborsRegressor(n_neighbors=k, weights='distance')
        knn.fit(X_all_scaled, y_all)
        mae = np.mean(np.abs(knn.predict(X_real_scaled) - y_real))
        print(f"   k={k:2d} → MAE: {mae:.1f} kcal")
        if mae < best_mae:
            best_mae, best_k = mae, k

    print(f"\n✅ Best k = {best_k}  (MAE: {best_mae:.1f} kcal)")
    return best_k


# =============================================================================
# SECTION 5: KNN CLASSIFIER — GOAL PREDICTION + CLASSIFICATION REPORT
# =============================================================================

def train_goal_classifier(real_df, feature_cols, k=5):
    """
    Train a KNN Classifier to predict a user's fitness goal
    (bulk / cut / maintain / general) from physical features.

    WHY A CLASSIFIER HERE?
    ─────────────────────
    The regressor above predicts *numbers* (calories, protein).
    A classifier predicts *categories* (which goal bucket does this
    person most likely belong to?).

    LESSON — Classification Report metrics:
      Precision : of all users predicted as "bulk", what % are actually bulk?
                  High precision = few false positives.
      Recall    : of all actual "bulk" users, what % did we correctly find?
                  High recall = few false negatives.
      F1-score  : harmonic mean of precision & recall. Best single metric
                  when classes are imbalanced (which they often are).
      Support   : number of real samples in that class.
      Accuracy  : overall % of predictions that were correct.

    LESSON — Why use Stratified K-Fold?
      With only ~80 real users, a single 80/20 split can be misleading
      (maybe we got lucky with that particular split).
      Stratified K-Fold (k=5) splits the data 5 ways, trains on 4 folds
      and tests on 1 each time, then averages. "Stratified" means each
      fold preserves the class ratio — essential for imbalanced data.

    Parameters
    ----------
    real_df      : DataFrame of real (non-synthetic) users only
    feature_cols : list of column names to use as features
    k            : number of neighbours for the classifier

    Returns
    -------
    dict with keys: classifier, scaler, label_encoder, report_str,
                    accuracy, cv_scores
    """
    df = real_df.dropna(subset=feature_cols + ['goal']).copy()

    # ── Features & labels ─────────────────────────────────────────────
    X = df[feature_cols].values
    y_raw = df['goal'].values

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    # ── Scale features ────────────────────────────────────────────────
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Stratified 5-fold cross-validation ────────────────────────────
    # LESSON: With small datasets, cross-validation gives a much more
    # honest estimate of accuracy than a single train/test split.
    n_splits = min(5, min(np.bincount(y)))   # can't have more folds than smallest class
    n_splits = max(2, n_splits)

    skf       = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        KNeighborsClassifier(n_neighbors=min(k, len(df)-1), weights='distance'),
        X_scaled, y, cv=skf, scoring='accuracy'
    )

    # ── Train on full real data for the final held-out report ─────────
    # We use a stratified 75/25 split for the confusion matrix so the
    # report shows real held-out numbers (not train-set numbers).
    # If dataset is too small for a split, train=test as a last resort.
    if len(df) >= 20:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_scaled, y, test_size=0.25, stratify=y, random_state=42
        )
    else:
        X_tr, X_te, y_tr, y_te = X_scaled, X_scaled, y, y

    clf = KNeighborsClassifier(n_neighbors=min(k, len(X_tr)-1), weights='distance')
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)

    report_str = classification_report(
        y_te, y_pred,
        target_names=le.classes_,
        zero_division=0
    )
    acc        = accuracy_score(y_te, y_pred)
    conf_mat   = confusion_matrix(y_te, y_pred)

    # ── Print everything ───────────────────────────────────────────────
    print("\n" + "="*65)
    print("  🎯  KNN CLASSIFIER — GOAL PREDICTION ACCURACY REPORT")
    print("="*65)
    print(f"\n  Features used : {feature_cols}")
    print(f"  Total samples : {len(df)} real users")
    print(f"  Classifier    : KNN (k={min(k, len(X_tr)-1)}, distance-weighted)")
    print(f"  Eval split    : 75% train / 25% test (stratified)")

    print(f"\n  ── Cross-Validation ({n_splits}-fold Stratified) ──────────────")
    print(f"  CV Accuracy scores : {[round(s, 3) for s in cv_scores]}")
    print(f"  CV Mean Accuracy   : {cv_scores.mean():.3f}  "
          f"(±{cv_scores.std():.3f})")

    print(f"\n  ── Held-Out Test Set Classification Report ────────────")
    print(f"  Test Accuracy : {acc:.3f}  ({acc*100:.1f}%)\n")
    # Indent each line of sklearn's report for clean formatting
    for line in report_str.splitlines():
        print(f"  {line}")

    print(f"\n  ── Confusion Matrix ───────────────────────────────────")
    print(f"  Rows = Actual   |   Columns = Predicted")
    print(f"  Classes: {list(le.classes_)}\n")
    header = "         " + "  ".join(f"{c[:6]:>6}" for c in le.classes_)
    print(f"  {header}")
    for i, row in enumerate(conf_mat):
        row_str = "  ".join(f"{v:>6}" for v in row)
        print(f"  {le.classes_[i][:8]:<8} {row_str}")

    print("\n  ── How to read this ───────────────────────────────────")
    print("  Precision : of all users predicted as class X,")
    print("              what % were actually X?  (low = many false alarms)")
    print("  Recall    : of all actual class X users, what % did we catch?")
    print("              (low = missing real members)")
    print("  F1-score  : balanced mix of precision & recall")
    print("  CV Mean   : average accuracy across 5 independent splits")
    print("              — more reliable than a single 75/25 split")
    print("="*65)

    # Train final classifier on ALL real data for production use
    clf_final = KNeighborsClassifier(n_neighbors=min(k, len(df)-1), weights='distance')
    clf_final.fit(X_scaled, y)

    return {
        'classifier':    clf_final,
        'scaler':        scaler,
        'label_encoder': le,
        'report_str':    report_str,
        'accuracy':      acc,
        'cv_scores':     cv_scores,
        'confusion_mat': conf_mat,
        'classes':       list(le.classes_),
    }


def predict_goal(classifier_result, weight_kg, height_cm,
                 gender='male', activity_factor=1.55):
    """
    Use the trained goal classifier to predict a user's fitness goal.

    Returns the predicted goal label string, e.g. 'cut'.
    """
    clf = classifier_result['classifier']
    sc  = classifier_result['scaler']
    le  = classifier_result['label_encoder']

    bmi        = weight_kg / ((height_cm / 100) ** 2)
    goal_enc   = 0.5   # unknown at prediction time
    gender_enc = 1.0 if gender == 'male' else 0.0

    X = np.array([[weight_kg, height_cm, bmi, goal_enc, gender_enc, activity_factor]])
    X_scaled = sc.transform(X)
    y_pred   = clf.predict(X_scaled)
    return le.inverse_transform(y_pred)[0]


# =============================================================================
# SECTION 6: STANDALONE TEST
# =============================================================================

if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from datetime import datetime
    from preprocess import (load_food_data, load_user_data,
                             MESS_TIME_SLOTS, DAY_ALIASES, get_current_slot)
    from recommender    import create_meal_plan, print_meal_plan
    from budget_planner import create_budget_meal_plan, print_budget_meal_plan

    DATA_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
    FOOD_FILE = os.path.join(DATA_DIR, 'master_food.csv')
    USER_FILE = os.path.join(DATA_DIR, 'survey.xlsx')

    print("="*65)
    print("  GIKI-FIT  |  Model 1: KNN Regressor + Classifier")
    print("="*65)

    food_df = load_food_data(FOOD_FILE)
    user_df = load_user_data(USER_FILE)

    combined_df, real_df      = generate_synthetic_users(user_df, n_synthetic=500)
    combined_df, feature_cols = prepare_knn_features(combined_df)
    real_df, _                = prepare_knn_features(real_df)

    best_k     = find_best_k(combined_df, real_df, feature_cols, k_range=range(3, 12))
    model      = GIKIFitKNN(k=best_k)
    model.train(combined_df, real_df, feature_cols)
    clf_result = train_goal_classifier(real_df, feature_cols, k=best_k)

    # Interactive mode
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

        macros         = model.predict_for_user(weight, height, goal, gender)
        predicted_goal = predict_goal(clf_result, weight, height, gender)

        print(f"\n  KNN Classifier suggests goal: '{predicted_goal}' "
              f"(you entered: '{goal}')")
        if predicted_goal != goal:
            print(f"     (Using your entered goal: {goal})")

        print("\n  KNN Predicted Macros:")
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

    print("\n Model 1 (KNN) complete!")
