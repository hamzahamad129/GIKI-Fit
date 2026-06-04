# =============================================================================
# FILE: main.py
# PURPOSE: Main pipeline — runs everything end to end.
#
# PIPELINE:
#   Data → Preprocess → Train KNN Regressor → Train KNN Classifier →
#   Classification Report → Recommend (with Mess time-lock) → Interactive
# =============================================================================

import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess    import (load_food_data, load_user_data,
                            list_mess_schedule, get_available_food,
                            MESS_TIME_SLOTS, DAY_ALIASES)
from knn_model     import (generate_synthetic_users, prepare_knn_features,
                            GIKIFitKNN, find_best_k,
                            train_goal_classifier, predict_goal)
from recommender   import create_meal_plan, print_meal_plan
from budget_planner import create_budget_meal_plan, print_budget_meal_plan


DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
FOOD_FILE  = os.path.join(DATA_DIR, 'master_food.csv')
USER_FILE  = os.path.join(DATA_DIR, 'survey.xlsx')

print("="*65)
print("  🏋️  GIKI-FIT NUTRITION OPTIMIZER  v2")
print("  Training pipeline starting…")
print("="*65)


# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================

print("\n📂 STEP 1: Loading Data")
food_df = load_food_data(FOOD_FILE)
user_df = load_user_data(USER_FILE)

# Print the weekly Mess schedule so the user can see what's locked when
list_mess_schedule(food_df)


# =============================================================================
# STEP 2: SYNTHETIC DATA + KNN REGRESSOR
# =============================================================================

print("\n🔬 STEP 2: Generating Synthetic Data")
combined_df, real_df = generate_synthetic_users(user_df, n_synthetic=500)

print("\n⚙️  STEP 3: Preparing Features")
combined_df, feature_cols = prepare_knn_features(combined_df)
real_df, _                = prepare_knn_features(real_df)

print("\n🎯 STEP 4: Finding Best K (Hyperparameter Tuning)")
best_k = find_best_k(combined_df, real_df, feature_cols, k_range=range(3, 12))

print("\n🧠 STEP 5: Training KNN Regressor (macro prediction)")
model = GIKIFitKNN(k=best_k)
model.train(combined_df, real_df, feature_cols)


# =============================================================================
# STEP 3: KNN CLASSIFIER + CLASSIFICATION REPORT
# =============================================================================

print("\n📊 STEP 6: Training KNN Goal Classifier + Accuracy Report")
clf_result = train_goal_classifier(real_df, feature_cols, k=best_k)


# =============================================================================
# STEP 4: BATCH MEAL PLANS FOR ALL REAL USERS (no time filter — planning mode)
# =============================================================================

print("\n📋 STEP 7: Generating Meal Plans for All Real Users")
print("-"*65)

results = []
for _, user in real_df.iterrows():
    predicted_macros = model.predict_for_user(
        weight_kg=user['weight_kg'], height_cm=user['height_cm'],
        goal=user['goal'], gender=user['gender_clean'],
        activity_factor=user['activity_factor']
    )
    n_meals   = 2 if user['goal'] == 'cut' else 3
    meal_plan, summary = create_meal_plan(
        food_df=food_df, macro_targets=predicted_macros,
        goal=user['goal'], n_meals=n_meals,
        current_day=None   # batch mode — no time constraint
    )
    results.append({
        'user': user.get('name', 'Unknown'), 'goal': user['goal'],
        'weight_kg': user['weight_kg'],       'height_cm': user['height_cm'],
        'predicted_macros': predicted_macros,
        'meal_plan': meal_plan,               'summary': summary,
    })

print(f"✅ Generated {len(results)} meal plans")

# Show one bulk and one cut example
print("\n📊 STEP 8: Sample Meal Plans")
shown = {'bulk': False, 'cut': False}
for r in results:
    if r['goal'] in shown and not shown[r['goal']]:
        shown[r['goal']] = True
        print_meal_plan(r['meal_plan'], r['summary'],
                        {'goal': r['goal'], 'weight': r['weight_kg']})
    if all(shown.values()):
        break


# =============================================================================
# STEP 5: INTERACTIVE MODE
# =============================================================================

print("\n" + "="*65)
print("  🎮 INTERACTIVE MODE — Enter your own details")
print("="*65)

# Determine current day and time automatically
now          = datetime.now()
current_day  = now.strftime('%A')   # e.g. 'Monday'
current_hour = now.hour

# Show what Mess slot (if any) is open right now
from preprocess import get_current_slot
open_slot = get_current_slot(current_hour)
if open_slot:
    w = MESS_TIME_SLOTS[open_slot]
    print(f"\n⏰ Current time: {now.strftime('%H:%M')} on {current_day}")
    print(f"   Mess slot open: {open_slot}  ({w['start']:02d}:00–{w['end']:02d}:00)")
else:
    print(f"\n⏰ Current time: {now.strftime('%H:%M')} on {current_day}")
    next_slots = {s: w for s, w in MESS_TIME_SLOTS.items() if w['start'] > current_hour}
    if next_slots:
        next_slot = min(next_slots, key=lambda s: next_slots[s]['start'])
        w = MESS_TIME_SLOTS[next_slot]
        print(f"   No Mess slot open right now.")
        print(f"   Next Mess slot: {next_slot} at {w['start']:02d}:00")
    else:
        print(f"   No more Mess slots today. Dinner ended at {MESS_TIME_SLOTS['Dinner']['end']:02d}:00.")

try:
    print("\nEnter your details:")
    weight = float(input("  Weight (kg)            : "))
    height = float(input("  Height (cm)            : "))
    goal   = input("  Goal (bulk/cut/maintain): ").strip().lower()
    gender = input("  Gender (male/female)   : ").strip().lower()
    meals  = int(input("  Meals per day (2 or 3) : ").strip())

    if goal   not in ['bulk','cut','maintain','general']: goal   = 'general'
    if gender not in ['male','female']:                   gender = 'male'
    if meals  not in [2, 3]:                              meals  = 3

    # Optional: override the day/time for testing
    day_override = input(
        f"\n  Override day? (press Enter for today = {current_day}): "
    ).strip()
    if day_override and day_override.lower() in DAY_ALIASES:
        current_day = DAY_ALIASES[day_override.lower()]

    hour_override = input(
        f"  Override hour 0-23? (press Enter for now = {current_hour:02d}:xx): "
    ).strip()
    if hour_override.isdigit():
        current_hour = int(hour_override)
        open_slot    = get_current_slot(current_hour)
        print(f"  → Simulating {current_day} at {current_hour:02d}:xx  "
              f"| Mess slot open: {open_slot or 'NONE'}")

    # Predict macros with KNN
    macros = model.predict_for_user(weight, height, goal, gender)

    # Also show what the classifier thinks the goal should be
    predicted_goal = predict_goal(clf_result, weight, height, gender)
    print(f"\n  🎯 Classifier suggests goal: '{predicted_goal}' "
          f"(you entered: '{goal}')")
    if predicted_goal != goal:
        print(f"     (Using your entered goal: {goal})")

    # Budget input
    budget_input = input("\n  Daily food budget in PKR (press Enter to skip): ").strip()

    if budget_input:
        try:
            daily_budget = float(budget_input)
            if daily_budget <= 0:
                raise ValueError("Budget must be positive")
            print(f"\n💰 Generating BUDGET meal plan "
                  f"(PKR {daily_budget:.0f}/day, {current_day})…")
            meal_plan, summary, budget_info = create_budget_meal_plan(
                food_df, macros, goal,
                daily_budget_pkr=daily_budget,
                n_meals=meals,
                current_day=current_day,
                current_hour=current_hour,
            )
            print_budget_meal_plan(meal_plan, summary, budget_info,
                                   {'goal': goal, 'weight': weight})
        except ValueError as e:
            print(f"\n  ⚠️  Invalid budget ({e}). Showing standard plan.")
            meal_plan, summary = create_meal_plan(
                food_df, macros, goal, n_meals=meals,
                current_day=current_day, current_hour=current_hour
            )
            print_meal_plan(meal_plan, summary, {'goal': goal, 'weight': weight})
    else:
        meal_plan, summary = create_meal_plan(
            food_df, macros, goal, n_meals=meals,
            current_day=current_day, current_hour=current_hour
        )
        print_meal_plan(meal_plan, summary, {'goal': goal, 'weight': weight})

except (KeyboardInterrupt, EOFError):
    print("\n(Skipping interactive mode)")

print("\n✅ Pipeline complete!")
