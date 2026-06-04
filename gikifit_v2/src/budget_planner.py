# =============================================================================
# FILE: budget_planner.py
# PURPOSE: Budget-aware meal planning with PKR constraint AND Mess time-lock.
#
# ALGORITHM: Budget-Constrained Greedy Knapsack
#   Same greedy approach as recommender.py BUT adds a hard PKR limit.
#   When budget is too small to meet all targets, falls back to
#   "max-protein-per-rupee" mode so the user still gets the best value.
#
# Mess schedule locking is inherited from get_available_food() — locked
# items are removed before scoring so they are never recommended.
# =============================================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from recommender import score_food_for_user


# =============================================================================
# SECTION 1: BUDGET FEASIBILITY CHECK
# =============================================================================

def assess_budget(food_df, daily_budget_pkr, macro_targets, goal, n_meals=3):
    """
    Estimate whether the budget can realistically meet the protein target.
    Returns mode: 'full' | 'tight' | 'protein_max'.
    """
    protein_target = macro_targets['protein']
    df = food_df[food_df['Price (PKR)'] > 0].copy()
    df = df.sort_values('Protein_per_PKR', ascending=False).reset_index(drop=True)

    cumulative_cost, cumulative_protein = 0.0, 0.0
    for _, row in df.iterrows():
        if cumulative_protein >= protein_target:
            break
        cumulative_cost    += row['Price (PKR)']
        cumulative_protein += row['Protein (g)']

    recommended_min  = cumulative_cost * 1.20
    budget_per_meal  = daily_budget_pkr / n_meals

    if daily_budget_pkr >= recommended_min:
        mode = 'full'
    elif daily_budget_pkr >= recommended_min * 0.60:
        mode = 'tight'
    else:
        mode = 'protein_max'

    return {
        'feasible':        daily_budget_pkr >= recommended_min * 0.50,
        'tight':           mode != 'full',
        'recommended_min': round(recommended_min, 0),
        'budget_per_meal': round(budget_per_meal, 0),
        'mode':            mode,
    }


# =============================================================================
# SECTION 2: BUDGET-AWARE GREEDY PICKER
# =============================================================================

def budget_greedy_picker(scored_df, calorie_budget, protein_target,
                         pkr_budget, n_items=3, avoid_items=None, mode='full'):
    """
    Greedy knapsack with both a calorie budget and a PKR budget.
    In 'protein_max' mode, re-ranks purely by protein-per-rupee.
    """
    df = scored_df.copy()
    if avoid_items:
        df = df[~df['Item'].isin(avoid_items)]
    df = df[df['Price (PKR)'] > 0]
    if len(df) == 0:
        return []

    if mode == 'protein_max':
        df = df.sort_values('Protein_per_PKR', ascending=False)
    elif mode == 'tight':
        ppr_max = df['Protein_per_PKR'].max()
        df['blended_score'] = (
            df['final_score'] * 0.50 +
            (df['Protein_per_PKR'] / (ppr_max + 1e-9)) * 0.50
        )
        df = df.sort_values('blended_score', ascending=False)

    meal_items    = []
    remaining_cal = calorie_budget
    remaining_pkr = pkr_budget

    for _, item in df.iterrows():
        if len(meal_items) >= n_items or remaining_pkr <= 0:
            break
        price_ok   = item['Price (PKR)'] <= remaining_pkr
        calorie_ok = (mode == 'protein_max') or (item['Calories (kcal)'] <= remaining_cal * 1.2)
        if price_ok and calorie_ok:
            meal_items.append({
                'item':         item['Item'],
                'restaurant':   item['Restaurant'],
                'source':       item['Source'],
                'calories':     int(item['Calories (kcal)']),
                'protein_g':    round(float(item['Protein (g)']), 1),
                'carbs_g':      round(float(item['Carbs (g)']),   1),
                'fat_g':        round(float(item['Fat (g)']),     1),
                'price_pkr':    round(item['Price (PKR)'], 0),
                'score':        round(item.get('final_score', item.get('blended_score', 0)), 3),
                'prot_per_pkr': round(item['Protein_per_PKR'], 4),
            })
            remaining_cal -= item['Calories (kcal)']
            remaining_pkr -= item['Price (PKR)']

    return meal_items


# =============================================================================
# SECTION 3: FULL BUDGET MEAL PLAN
# =============================================================================

def create_budget_meal_plan(food_df, macro_targets, goal,
                            daily_budget_pkr, n_meals=3,
                            current_day=None, current_hour=None):
    """
    Build a complete daily meal plan with both PKR and Mess time constraints.

    Parameters
    ----------
    food_df          : full food DataFrame
    macro_targets    : dict with calories/protein/carbs/fat
    goal             : 'bulk' | 'cut' | 'maintain'
    daily_budget_pkr : max PKR to spend today
    n_meals          : 2 or 3
    current_day      : weekday string e.g. 'Monday'
    current_hour     : int 0-23 (None = system clock per slot)

    The Mess schedule filter is applied per meal slot, identical to
    create_meal_plan() in recommender.py.
    """
    from preprocess import get_available_food, MESS_TIME_SLOTS

    budget_info = assess_budget(food_df, daily_budget_pkr, macro_targets,
                                goal, n_meals)
    mode = budget_info['mode']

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

    cal_total = sum(m['calorie_pct'] for m in meal_splits)
    for ms in meal_splits:
        ms['pkr_budget'] = round(daily_budget_pkr * (ms['calorie_pct'] / cal_total), 0)

    meal_plan   = []
    used_items  = []
    total_spent = 0.0

    for meal_info in meal_splits:
        meal_type = meal_info['meal_type']

        # Apply Mess schedule filter at this slot's start hour
        slot_hour = MESS_TIME_SLOTS[meal_type]['start']
        meal_food = get_available_food(food_df,
                                       current_day=current_day,
                                       current_hour=slot_hour)

        type_mask          = (meal_food['Meal_Type'] == meal_type) | (meal_food['Meal_Type'] == 'Any')
        meal_food_filtered = meal_food[type_mask]
        if len(meal_food_filtered) < 5:
            meal_food_filtered = meal_food

        cal_budget  = int(macro_targets['calories'] * meal_info['calorie_pct'])
        prot_target = int(macro_targets['protein']  * meal_info['protein_pct'])
        pkr_budget  = meal_info['pkr_budget']

        scored = score_food_for_user(meal_food_filtered, macro_targets, goal,
                                     meal_budget_pct=meal_info['calorie_pct'])

        items = budget_greedy_picker(scored, cal_budget, prot_target,
                                     pkr_budget=pkr_budget, n_items=3,
                                     avoid_items=used_items, mode=mode)

        # Fallback: cheapest high-protein item that fits budget
        if not items:
            fallback = meal_food_filtered[~meal_food_filtered['Item'].isin(used_items)]
            fallback = fallback[fallback['Price (PKR)'] <= pkr_budget]
            fallback = fallback.sort_values('Protein_per_PKR', ascending=False)
            if len(fallback) > 0:
                row = fallback.iloc[0]
                items = [{
                    'item':         row['Item'],     'restaurant': row['Restaurant'],
                    'source':       row['Source'],   'calories':   int(row['Calories (kcal)']),
                    'protein_g':    round(float(row['Protein (g)']), 1),
                    'carbs_g':      round(float(row['Carbs (g)']),   1),
                    'fat_g':        round(float(row['Fat (g)']),     1),
                    'price_pkr':    round(row['Price (PKR)'], 0),
                    'score':        0.0,
                    'prot_per_pkr': round(row['Protein_per_PKR'], 4),
                }]

        used_items.extend([i['item'] for i in items])

        meal_cost    = sum(i['price_pkr'] for i in items)
        total_spent += meal_cost

        meal_plan.append({
            'meal_name':      meal_info['name'],
            'target_cal':     cal_budget,
            'actual_cal':     sum(i['calories']  for i in items),
            'target_protein': prot_target,
            'actual_protein': sum(i['protein_g'] for i in items),
            'cost_pkr':       meal_cost,
            'pkr_budget':     pkr_budget,
            'items':          items,
        })

    summary = {
        'total_calories':   sum(m['actual_cal']     for m in meal_plan),
        'total_protein':    sum(m['actual_protein']  for m in meal_plan),
        'target_calories':  macro_targets['calories'],
        'target_protein':   macro_targets['protein'],
        'total_cost_pkr':   total_spent,
        'daily_budget_pkr': daily_budget_pkr,
        'budget_remaining': round(daily_budget_pkr - total_spent, 0),
        'calorie_coverage': round(
            sum(m['actual_cal'] for m in meal_plan) / macro_targets['calories'] * 100, 1),
        'protein_coverage': round(
            sum(m['actual_protein'] for m in meal_plan) / macro_targets['protein'] * 100, 1),
        'budget_used_pct':  round(total_spent / daily_budget_pkr * 100, 1)
                            if daily_budget_pkr > 0 else 0,
    }

    return meal_plan, summary, budget_info


# =============================================================================
# SECTION 4: PRETTY PRINT
# =============================================================================

def print_budget_meal_plan(meal_plan, summary, budget_info, user_info):
    mode_labels = {
        'full':        '✅ Full nutrition plan (budget sufficient)',
        'tight':       '⚠️  Tight budget — optimising protein value',
        'protein_max': '🚨 Low budget — maximising protein per rupee',
    }
    print("\n" + "="*65)
    print("  💰 GIKI-FIT BUDGET MEAL PLANNER")
    print(f"  Goal  : {user_info.get('goal','').upper()} | Weight: {user_info.get('weight','?')}kg")
    print(f"  Budget: PKR {summary['daily_budget_pkr']:.0f}/day  "
          f"(recommended ≥ PKR {budget_info['recommended_min']:.0f})")
    print(f"  Status: {mode_labels.get(budget_info['mode'],'')}")
    print("="*65)

    for meal in meal_plan:
        bar = f"PKR {meal['cost_pkr']:.0f} / {meal['pkr_budget']:.0f}"
        print(f"\n{meal['meal_name']}  "
              f"(Target: {meal['target_cal']} kcal | {meal['target_protein']}g prot | {bar})")
        print(f"  {'Item':<38} {'Cal':>5} {'Pro':>5} {'PKR':>7}")
        print(f"  {'-'*57}")
        for it in meal['items']:
            name = f"{it['item']} ({it['source']})"[:38]
            print(f"  {name:<38} {it['calories']:>5} {it['protein_g']:>4.0f}g {it['price_pkr']:>7.0f}")
        print(f"  {'MEAL TOTAL':<38} {meal['actual_cal']:>5} "
              f"{meal['actual_protein']:>4.0f}g {meal['cost_pkr']:>7.0f}")

    print("\n" + "-"*65)
    print(f"  DAILY TOTALS")
    print(f"  Calories : {summary['total_calories']} / {summary['target_calories']}  ({summary['calorie_coverage']}%)")
    print(f"  Protein  : {summary['total_protein']:.0f}g / {summary['target_protein']}g  ({summary['protein_coverage']}%)")
    print(f"  Spent    : PKR {summary['total_cost_pkr']:.0f} of PKR {summary['daily_budget_pkr']:.0f}  ({summary['budget_used_pct']}%)")
    rem = summary['budget_remaining']
    if rem >= 0:
        print(f"  Remaining: PKR {rem:.0f} left over")
    else:
        print(f"  Over budget by PKR {abs(rem):.0f}")

    if budget_info['mode'] == 'protein_max':
        print(f"\n  💡 TIP: Very tight budget. Items shown give max protein/rupee.")
        print(f"     Increase to ≈ PKR {budget_info['recommended_min']:.0f}/day for a balanced plan.")
    elif budget_info['mode'] == 'tight':
        print(f"\n  💡 TIP: Increase budget to ≈ PKR {budget_info['recommended_min']:.0f}/day")
        print(f"     to comfortably hit your protein target.")
    print("="*65)
