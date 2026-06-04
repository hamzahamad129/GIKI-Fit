# =============================================================================
# FILE: recommender.py
# PURPOSE: Score food items and assemble optimal meal plans.
#          Respects the weekly Mess schedule with strict time-slot locking.
#
# ALGORITHM: Greedy Knapsack
#   Think of your daily calorie budget as a "knapsack".
#   We greedily pick the best foods until the budget is filled.
#   Mess items are filtered BEFORE scoring, so locked items are invisible.
# =============================================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# SECTION 1: SCORE EACH FOOD ITEM FOR A GIVEN USER
# =============================================================================

def score_food_for_user(food_df, macro_targets, goal, meal_budget_pct=1.0):
    """
    Score every food item based on how well it fits this user's goals.

    SCORING FORMULA (Composite / Multi-Criteria):
      BULK  : protein×0.35 + calorie×0.30 + bulk_score×0.25 + value×0.10
      CUT   : protein×0.45 + low_cal×0.25 + cut_score×0.20  + value×0.10
      OTHER : protein×0.35 + calorie×0.30 + avg_score×0.20  + value×0.15
    """
    df = food_df.copy()

    target_cal  = macro_targets['calories'] * meal_budget_pct
    target_prot = macro_targets['protein']  * meal_budget_pct

    df['protein_score'] = (df['Protein (g)'] / (target_prot + 1)).clip(0, 1)

    if goal == 'bulk':
        df['calorie_score'] = (df['Calories (kcal)'] / (target_cal + 1)).clip(0, 1.2)
    else:
        df['calorie_score'] = df['protein_score'] / (df['Calories (kcal)'] / (target_cal + 1) + 0.01)
        df['calorie_score'] = df['calorie_score'].clip(0, 2)
        mx = df['calorie_score'].max()
        if mx > 0:
            df['calorie_score'] /= mx

    val_max = df['Protein_per_PKR'].max()
    df['value_score'] = (df['Protein_per_PKR'] / (val_max + 0.0001)).clip(0, 1)

    if goal == 'bulk':
        df['goal_score'] = df['Bulk_score_norm']
        w = {'protein': 0.35, 'calorie': 0.30, 'goal': 0.25, 'value': 0.10}
    elif goal == 'cut':
        df['goal_score'] = df['Cut_score_norm']
        w = {'protein': 0.45, 'calorie': 0.25, 'goal': 0.20, 'value': 0.10}
    else:
        df['goal_score'] = (df['Cut_score_norm'] + df['Bulk_score_norm']) / 2
        w = {'protein': 0.35, 'calorie': 0.30, 'goal': 0.20, 'value': 0.15}

    df['final_score'] = (
        df['protein_score'] * w['protein'] +
        df['calorie_score'] * w['calorie'] +
        df['goal_score']    * w['goal']    +
        df['value_score']   * w['value']
    )

    return df.sort_values('final_score', ascending=False)


# =============================================================================
# SECTION 2: GREEDY KNAPSACK MEAL ASSEMBLY
# =============================================================================

def greedy_meal_picker(scored_food_df, calorie_budget, protein_target,
                       n_items=3, source_filter=None, avoid_items=None):
    """
    Greedily pick the best food items within a calorie budget.

    LESSON: Always pick the locally best option that still fits.
    Fast in practice; not always globally optimal (that needs DP).
    """
    df = scored_food_df.copy()
    if avoid_items:
        df = df[~df['Item'].isin(avoid_items)]
    if source_filter:
        df = df[df['Source'] == source_filter]
    if len(df) == 0:
        return []

    meal_items         = []
    remaining_calories = calorie_budget
    remaining_protein  = protein_target

    for _, item in df.iterrows():
        if len(meal_items) >= n_items:
            break
        item_cal = item['Calories (kcal)']
        if item_cal <= remaining_calories * 1.2:
            meal_items.append({
                'item':       item['Item'],
                'restaurant': item['Restaurant'],
                'source':     item['Source'],
                'calories':   int(item_cal),
                'protein_g':  int(item['Protein (g)']),
                'carbs_g':    int(item['Carbs (g)']),
                'fat_g':      int(item['Fat (g)']),
                'price_pkr':  round(item['Price (PKR)'], 0),
                'score':      round(item['final_score'], 3),
            })
            remaining_calories -= item_cal
            remaining_protein  -= item['Protein (g)']
            if remaining_calories <= 0:
                break

    return meal_items


# =============================================================================
# SECTION 3: FULL DAILY MEAL PLAN
# =============================================================================

def create_meal_plan(food_df, macro_targets, goal, n_meals=3,
                     preferred_sources=None, daily_budget_pkr=None,
                     current_day=None, current_hour=None):
    """
    Create a complete daily meal plan, enforcing the Mess time-slot schedule.

    Parameters
    ----------
    food_df          : full food DataFrame (all items, all days)
    macro_targets    : dict with calories / protein / carbs / fat
    goal             : 'bulk' | 'cut' | 'maintain' | 'general'
    n_meals          : 2 or 3
    preferred_sources: list of source preferences per meal slot
    daily_budget_pkr : optional PKR spending cap
    current_day      : weekday string e.g. 'Monday'.
                       When provided, ONLY Mess items scheduled for today
                       AND currently within their time window are shown.
                       All other Mess items are locked until next week.
    current_hour     : int 0-23. Pass None to read the system clock.

    LESSON (Mess schedule):
        The constraint is applied PER MEAL SLOT via get_available_food().
        At 08:30 on Monday: only Monday Breakfast Mess items are unlocked.
        At 10:00 on Monday: no Mess items are available (between slots).
        At 13:00 on Monday: only Monday Lunch Mess items are unlocked.
        Each Mess dish appears once per week, then is gone until next week.
    """
    from preprocess import get_available_food

    if n_meals == 3:
        meal_splits = [
            {'name': '🌅 Breakfast', 'calorie_pct': 0.30, 'protein_pct': 0.25, 'meal_type': 'Breakfast'},
            {'name': '☀️  Lunch',    'calorie_pct': 0.40, 'protein_pct': 0.40, 'meal_type': 'Lunch'},
            {'name': '🌙 Dinner',   'calorie_pct': 0.30, 'protein_pct': 0.35, 'meal_type': 'Dinner'},
        ]
    else:
        meal_splits = [
            {'name': '☀️  Lunch',  'calorie_pct': 0.55, 'protein_pct': 0.55, 'meal_type': 'Lunch'},
            {'name': '🌙 Dinner', 'calorie_pct': 0.45, 'protein_pct': 0.45, 'meal_type': 'Dinner'},
        ]

    meal_plan   = []
    used_items  = []
    total_spent = 0

    for meal_info in meal_splits:
        meal_type = meal_info['meal_type']

        # ── Mess schedule filter: lock items not available right now ───
        # Temporarily override the hour to the slot's midpoint when planning
        # a full day in advance (so each meal slot checks its own window).
        from preprocess import MESS_TIME_SLOTS
        slot_hour = MESS_TIME_SLOTS[meal_type]['start']   # use start of slot
        effective_hour = current_hour if current_hour is not None else slot_hour

        meal_food = get_available_food(
            food_df,
            current_day=current_day,
            current_hour=slot_hour   # check availability at that slot's window
        )

        # Filter by meal type (TUC/Cafe 'Any' items pass through always)
        type_mask          = (meal_food['Meal_Type'] == meal_type) | (meal_food['Meal_Type'] == 'Any')
        meal_food_filtered = meal_food[type_mask]
        if len(meal_food_filtered) < 5:
            meal_food_filtered = meal_food

        # Source preference
        source = None
        if preferred_sources and len(preferred_sources) > 0:
            meal_idx = meal_splits.index(meal_info)
            source   = preferred_sources[meal_idx % len(preferred_sources)]

        cal_budget  = int(macro_targets['calories'] * meal_info['calorie_pct'])
        prot_target = int(macro_targets['protein']  * meal_info['protein_pct'])

        scored = score_food_for_user(
            meal_food_filtered, macro_targets, goal,
            meal_budget_pct=meal_info['calorie_pct']
        )

        items = greedy_meal_picker(scored, cal_budget, prot_target,
                                   n_items=3, source_filter=source,
                                   avoid_items=used_items)
        if not items:
            items = greedy_meal_picker(scored, cal_budget, prot_target,
                                       n_items=3, source_filter=None,
                                       avoid_items=used_items)

        used_items.extend([i['item'] for i in items])

        meal_calories = sum(i['calories']  for i in items)
        meal_protein  = sum(i['protein_g'] for i in items)
        meal_cost     = sum(i['price_pkr'] for i in items)
        total_spent  += meal_cost

        meal_plan.append({
            'meal_name':      meal_info['name'],
            'target_cal':     cal_budget,
            'actual_cal':     meal_calories,
            'target_protein': prot_target,
            'actual_protein': meal_protein,
            'cost_pkr':       meal_cost,
            'items':          items,
        })

    summary = {
        'total_calories':   sum(m['actual_cal']     for m in meal_plan),
        'total_protein':    sum(m['actual_protein']  for m in meal_plan),
        'target_calories':  macro_targets['calories'],
        'target_protein':   macro_targets['protein'],
        'total_cost_pkr':   total_spent,
        'calorie_coverage': round(
            sum(m['actual_cal'] for m in meal_plan) / macro_targets['calories'] * 100, 1),
        'protein_coverage': round(
            sum(m['actual_protein'] for m in meal_plan) / macro_targets['protein'] * 100, 1),
    }

    return meal_plan, summary


# =============================================================================
# SECTION 4: PRETTY PRINT
# =============================================================================

def print_meal_plan(meal_plan, summary, user_info):
    print("\n" + "="*60)
    print(f"  🍽️  GIKI-FIT MEAL PLAN")
    print(f"  Goal: {user_info.get('goal','').upper()} | "
          f"Weight: {user_info.get('weight','?')}kg | "
          f"Target: {summary['target_calories']} kcal")
    print("="*60)
    for meal in meal_plan:
        print(f"\n{meal['meal_name']}  "
              f"(Target: {meal['target_cal']} kcal | {meal['target_protein']}g protein)")
        print(f"  {'Item':<35} {'Cal':>5} {'Pro':>5} {'PKR':>6}")
        print(f"  {'-'*55}")
        for item in meal['items']:
            name = f"{item['item']} ({item['source']})"[:35]
            print(f"  {name:<35} {item['calories']:>5} {item['protein_g']:>4}g {item['price_pkr']:>6.0f}")
        print(f"  {'MEAL TOTAL':<35} {meal['actual_cal']:>5} {meal['actual_protein']:>4}g {meal['cost_pkr']:>6.0f}")
    print("\n" + "-"*60)
    print(f"  DAILY TOTALS:")
    print(f"  Calories : {summary['total_calories']} / {summary['target_calories']}  ({summary['calorie_coverage']}%)")
    print(f"  Protein  : {summary['total_protein']}g / {summary['target_protein']}g  ({summary['protein_coverage']}%)")
    print(f"  Est. Cost: PKR {summary['total_cost_pkr']:.0f}")
    print("="*60)


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocess import load_food_data

    food = load_food_data('../data/master_food.csv')
    macro_targets = {'calories': 2200, 'protein': 165, 'carbs': 165, 'fat': 73}

    print("\n--- Plan for Monday at 08:30 (Breakfast slot open) ---")
    mp, sm = create_meal_plan(food, macro_targets, 'cut', n_meals=3,
                              current_day='Monday', current_hour=8)
    print_meal_plan(mp, sm, {'goal': 'cut', 'weight': 75})
