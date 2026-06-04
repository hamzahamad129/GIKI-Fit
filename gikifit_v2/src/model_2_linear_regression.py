# =============================================================================
# FILE: model_2_linear_regression.py
# MODEL: Linear Regression (Macro Target Prediction)
# DS211 — GIKI-Fit Nutrition Optimizer
#
# WHAT IT DOES:
#   Uses physical features (weight, height, BMI, goal, gender, activity)
#   to predict daily macro targets: calories, protein, carbs, fat.
#
# WHY LINEAR REGRESSION?
#   It is the simplest regression model and acts as a BASELINE.
#   If KNN Regressor (model 1) beats it by a large margin, the
#   macro-feature relationship is non-linear, justifying KNN's complexity.
#
# ALGORITHM:
#   Fits: y = w1*x1 + w2*x2 + ... + wn*xn + b
#   Learns weights by minimising the Sum of Squared Errors (OLS).
#
# ACCURACY METRICS:
#   MAE  — Mean Absolute Error (same unit as prediction, e.g. kcal)
#   RMSE — Root Mean Squared Error (penalises big errors more than MAE)
#   R²   — Coefficient of Determination
#          1.0 = perfect fit  |  0.0 = model is no better than the mean
# =============================================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model  import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics       import mean_absolute_error, r2_score, mean_squared_error

from preprocess  import load_food_data, load_user_data
from knn_model   import generate_synthetic_users, prepare_knn_features


# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(__file__), '..', 'data')
FOOD_FILE = os.path.join(DATA_DIR, 'master_food.csv')
USER_FILE = os.path.join(DATA_DIR, 'survey.xlsx')


# =============================================================================
# TRAINING FUNCTION
# =============================================================================

def train_linear_regression(combined_df, real_df, feature_cols):
    """
    Train one Linear Regression model per macro target.

    Parameters
    ----------
    combined_df  : real + synthetic users (training set)
    real_df      : real users only (validation set)
    feature_cols : list of feature column names

    Returns
    -------
    dict with trained models, scaler, and per-macro evaluation results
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

    models  = {}
    results = {}

    print("\n" + "="*65)
    print("  📈  MODEL 2: LINEAR REGRESSION — MACRO PREDICTION")
    print("="*65)
    print(f"  Features : {feature_cols}")
    print(f"  Train    : {len(combined_df)} users (real + synthetic)")
    print(f"  Validate : {len(real_df)} real users")
    print()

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

    print()
    print("  ── How to read ────────────────────────────────────────")
    print("  MAE  : Average error in the unit of the target")
    print("         (kcal for calories, grams for protein/carbs/fat)")
    print("  RMSE : Like MAE but punishes large errors more heavily")
    print("  R²   : 1.0 = perfect  |  0.0 = no better than guessing")
    print("         R² > 0.7 is considered a good fit")
    print("="*65)

    return {'models': models, 'scaler': scaler,
            'results': results, 'feature_cols': feature_cols}


def predict_macros_lr(lr_result, weight_kg, height_cm, goal,
                      gender='male', activity_factor=1.55):
    """Predict macros for one user using Linear Regression."""
    bmi        = weight_kg / ((height_cm / 100) ** 2)
    goal_map   = {'bulk': 1.0, 'cut': 0.0, 'maintain': 0.5, 'general': 0.5}
    goal_enc   = goal_map.get(goal, 0.5)
    gender_enc = 1.0 if gender == 'male' else 0.0
    X          = np.array([[weight_kg, height_cm, bmi,
                             goal_enc, gender_enc, activity_factor]])
    X_scaled   = lr_result['scaler'].transform(X)
    return {name: int(round(m.predict(X_scaled)[0]))
            for name, m in lr_result['models'].items()}


# =============================================================================
# STANDALONE ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    from datetime import datetime
    from preprocess import (MESS_TIME_SLOTS, DAY_ALIASES, get_current_slot)
    from recommender    import create_meal_plan, print_meal_plan
    from budget_planner import create_budget_meal_plan, print_budget_meal_plan

    print("="*65)
    print("  🏋️  GIKI-FIT  |  Model 2: Linear Regression")
    print("="*65)

    food_df = load_food_data(FOOD_FILE)
    user_df = load_user_data(USER_FILE)

    combined_df, real_df      = generate_synthetic_users(user_df, n_synthetic=500)
    combined_df, feature_cols = prepare_knn_features(combined_df)
    real_df, _                = prepare_knn_features(real_df)

    lr_result = train_linear_regression(combined_df, real_df, feature_cols)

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

        macros = predict_macros_lr(lr_result, weight, height, goal, gender)

        print("\n  Linear Regression Predicted Macros:")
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

    print("\n Model 2 (Linear Regression) complete!")