# =============================================================================
# FILE: preprocess.py
# PURPOSE: Clean and prepare our two datasets for the model
#
# LESSON: Real-world data is MESSY. Users type heights like "5'7", "5 7",
# "5ft 7in", "169cm" — all meaning the same thing. Before any ML model
# can work, we must convert everything to the same unit (meters/kg).
# This step is called "Data Cleaning" or "Preprocessing".
# =============================================================================

import pandas as pd
import numpy as np
import re
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')


# =============================================================================
# SECTION 1: CLEAN THE FOOD DATASET
# =============================================================================

def load_food_data(filepath):
    """
    Load and clean the food CSV.
    Mess items KEEP their real Day/Meal_Type values (they are never overwritten
    with 'Any'). TUC/Cafe items have no day constraint so they get 'Any'.
    """
    df = pd.read_csv(filepath)

    df = df[df['Calories (kcal)'] > 0].copy()
    df = df[df['Protein (g)'] >= 0].copy()

    # Only non-Mess items get 'Any' as fallback — Mess keeps its real values.
    def fill_meal_type(row):
        if row['Source'] == 'Mess':
            return row['Meal_Type']   # keep exact slot (Breakfast/Lunch/Dinner)
        return row['Meal_Type'] if pd.notna(row['Meal_Type']) else 'Any'

    def fill_day(row):
        if row['Source'] == 'Mess':
            return row['Day']         # keep exact day (Monday/Friday/…)
        return row['Day'] if pd.notna(row['Day']) else 'Any'

    df['Meal_Type'] = df.apply(fill_meal_type, axis=1)
    df['Day']       = df.apply(fill_day,       axis=1)

    for col in ['Cut_score', 'Bulk_score']:
        min_val, max_val = df[col].min(), df[col].max()
        if max_val > min_val:
            df[col + '_norm'] = (df[col] - min_val) / (max_val - min_val)
        else:
            df[col + '_norm'] = 0.5

    print(f"✅ Food data loaded: {len(df)} items from {df['Source'].nunique()} sources")
    print(f"   Sources: {df['Source'].unique().tolist()}")
    return df


# =============================================================================
# SECTION 1b: MESS SCHEDULE — STRICT TIME-SLOT LOCKING
# =============================================================================

DAY_ALIASES = {
    'monday':    'Monday',    'mon': 'Monday',
    'tuesday':   'Tuesday',   'tue': 'Tuesday',
    'wednesday': 'Wednesday', 'wed': 'Wednesday',
    'thursday':  'Thursday',  'thu': 'Thursday',
    'friday':    'Friday',    'fri': 'Friday',
    'saturday':  'Saturday',  'sat': 'Saturday',
    'sunday':    'Sunday',    'sun': 'Sunday',
}

# Real GIKI Mess serving windows (24-hour clock).
# Once a slot ends the food is GONE until next week's same slot.
MESS_TIME_SLOTS = {
    'Breakfast': {'start':  7, 'end':  9},   # 07:00 – 09:00
    'Lunch':     {'start': 12, 'end': 14},   # 12:00 – 14:00
    'Dinner':    {'start': 19, 'end': 21},   # 19:00 – 21:00
}


def get_current_slot(current_hour=None):
    """
    Return which Mess meal slot is currently open, or None if none is open.

    Parameters
    ----------
    current_hour : int 0-23. Pass None to read the real system clock.

    Returns
    -------
    'Breakfast' | 'Lunch' | 'Dinner' | None

    LESSON: This embodies the core rule — Mess food only exists during its
    serving window. One minute after closing it is completely gone and comes
    back exactly one week later at the same slot.
    """
    if current_hour is None:
        current_hour = datetime.now().hour
    for slot, w in MESS_TIME_SLOTS.items():
        if w['start'] <= current_hour < w['end']:
            return slot
    return None


def get_available_food(food_df, current_day=None, current_hour=None):
    """
    Return only items available RIGHT NOW, enforcing the weekly Mess schedule
    with strict time-slot locking.

    Availability rules
    ------------------
    TUC / Cafe  ─ always available (Day = 'Any', no time restriction).

    Mess        ─ available ONLY when ALL THREE conditions hold simultaneously:
                    1.  current_day  matches the item's scheduled Day
                    2.  current_hour falls inside the item's Meal_Type window
                    3.  The item's Meal_Type equals the currently open slot

                  If ANY condition fails → item is LOCKED until next week's
                  identical day + time slot.

    Parameters
    ----------
    food_df      : full DataFrame from load_food_data()
    current_day  : weekday string e.g. 'Monday', 'fri'.
                   Pass None for batch / training mode (all items available).
    current_hour : int 0-23.  Pass None to read the system clock.

    Returns
    -------
    DataFrame with an 'available_note' column.
    """
    df = food_df.copy()

    # Batch / training mode — no constraints
    if current_day is None:
        df['available_note'] = 'always'
        return df

    # Resolve inputs
    day_key   = DAY_ALIASES.get(current_day.strip().lower())
    if day_key is None:
        print(f"⚠️  Unknown day '{current_day}'. No Mess items will be shown.")
        day_key = '__no_match__'

    open_slot = get_current_slot(current_hour)
    hour_used = current_hour if current_hour is not None else datetime.now().hour

    non_mess = df[df['Source'] != 'Mess'].copy()
    mess_all  = df[df['Source'] == 'Mess'].copy()
    non_mess['available_note'] = 'always'

    if open_slot is None:
        # No slot is open right now — all Mess food is locked
        mess_avail    = pd.DataFrame(columns=list(mess_all.columns) + ['available_note'])
        locked_reason = "no Mess slot is currently open"
    else:
        day_ok  = mess_all['Day']       == day_key
        slot_ok = mess_all['Meal_Type'] == open_slot
        mess_avail = mess_all[day_ok & slot_ok].copy()
        mess_avail['available_note'] = f'mess_{day_key}_{open_slot}'
        locked_reason = f"wrong day or wrong slot (open: {open_slot})"

    available = pd.concat([non_mess, mess_avail], ignore_index=True)

    # ── Console summary ───────────────────────────────────────────────
    n_total  = len(mess_all)
    n_avail  = len(mess_avail)
    n_locked = n_total - n_avail

    window  = MESS_TIME_SLOTS.get(open_slot, {})
    win_str = (f"{window['start']:02d}:00–{window['end']:02d}:00"
               if open_slot else "N/A")

    print(f"\n📅 Mess schedule filter")
    print(f"   Day       : {day_key}")
    print(f"   Time      : {hour_used:02d}:xx  →  Open slot: {open_slot or 'NONE'} ({win_str})")
    print(f"   Available : {n_avail}/{n_total} Mess items")

    if n_locked > 0:
        print(f"   🔒 Locked  : {n_locked} item(s) — {locked_reason}")
        print(f"      Returns next week at their scheduled slot:")
        locked_df = mess_all[~mess_all.index.isin(mess_avail.index)]
        for _, row in locked_df.iterrows():
            w = MESS_TIME_SLOTS.get(row['Meal_Type'], {})
            ws = f"{w.get('start',0):02d}:00–{w.get('end',0):02d}:00" if w else "?"
            print(f"      • [{row['Day']} {row['Meal_Type']} {ws}]  {row['Item']}")

    return available


def list_mess_schedule(food_df):
    """Print the full weekly Mess schedule with time windows."""
    mess = food_df[food_df['Source'] == 'Mess'][[
        'Day', 'Meal_Type', 'Item', 'Calories (kcal)', 'Protein (g)', 'Price (PKR)'
    ]].copy()

    day_order  = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    slot_order = ['Breakfast','Lunch','Dinner']
    mess['_do'] = mess['Day'].apply(lambda d: day_order.index(d) if d in day_order else 99)
    mess['_so'] = mess['Meal_Type'].apply(lambda s: slot_order.index(s) if s in slot_order else 99)
    mess = mess.sort_values(['_do','_so']).drop(columns=['_do','_so'])

    print("\n" + "="*74)
    print("  📋  WEEKLY MESS SCHEDULE  (each dish available ONCE per week only)")
    print("="*74)
    cur_day = None
    for _, row in mess.iterrows():
        if row['Day'] != cur_day:
            cur_day = row['Day']
            print(f"\n  📆  {cur_day}")
        slot   = row['Meal_Type']
        window = MESS_TIME_SLOTS.get(slot, {})
        win    = f"{window['start']:02d}:00–{window['end']:02d}:00" if window else "?"
        name   = row['Item'][:36]
        print(f"    [{slot:<9} {win}]  {name:<36} "
              f"{int(row['Calories (kcal)']):>4} kcal  "
              f"{int(row['Protein (g)']):>2}g prot  "
              f"PKR {row['Price (PKR)']:.0f}")
    print("="*74)


# =============================================================================
# SECTION 2: CLEAN THE USER SURVEY DATASET
# =============================================================================

def parse_height_to_cm(height_str):
    if pd.isna(height_str):
        return np.nan
    h = str(height_str).strip().lower()
    cm_match = re.search(r'(\d+(?:\.\d+)?)\s*cm', h)
    if cm_match:
        return float(cm_match.group(1))
    fi_match = re.search(r"(\d+)\s*(?:ft|feet|'|′)?\s*[,\s'\"']?\s*(\d+)\s*(?:in|inch|inches|\")?", h)
    if fi_match:
        return round((int(fi_match.group(1)) * 30.48) + (int(fi_match.group(2)) * 2.54), 1)
    dec_match = re.match(r'^(\d)\.(\d{1,2})$', h)
    if dec_match:
        return round((int(dec_match.group(1)) * 30.48) + (int(dec_match.group(2)) * 2.54), 1)
    num_match = re.match(r'^(\d+(?:\.\d+)?)$', h)
    if num_match:
        val = float(num_match.group(1))
        return val * 100 if val < 3 else val * 30.48
    return np.nan


def parse_weight_to_kg(weight_str):
    if pd.isna(weight_str):
        return np.nan
    w = str(weight_str).strip().lower()
    m = re.search(r'(\d+(?:\.\d+)?)', w)
    if m:
        val = float(m.group(1))
        if 30 <= val <= 250:
            return val
    return np.nan


def map_goal(goal_str):
    if pd.isna(goal_str):
        return 'maintain'
    g = str(goal_str).lower()
    if 'bulk' in g:   return 'bulk'
    if 'cut'  in g:   return 'cut'
    if 'maintain' in g: return 'maintain'
    return 'general'


def map_activity(gym_days_str, duration_str):
    if pd.isna(gym_days_str):
        return 1.2
    g = str(gym_days_str).lower()
    d = str(duration_str).lower() if not pd.isna(duration_str) else ''
    if '0 day' in g or "don't train" in g: return 1.2
    if '1–2' in g or '1-2' in g:          return 1.375
    if '3–4' in g or '3-4' in g:          return 1.55
    if '5–6' in g or '5-6' in g:          return 1.725
    if 'every day' in g:
        return 1.9 if '90+' in d else 1.725
    return 1.375


def calculate_tdee(weight_kg, height_cm, gender='male', age=20, activity_factor=1.55):
    if pd.isna(weight_kg) or pd.isna(height_cm):
        return None
    if gender == 'female':
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) - 161
    else:
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) + 5
    return round(bmr * activity_factor)


def calculate_macro_targets(tdee, goal):
    if tdee is None:
        return None
    if goal == 'bulk':
        target_calories = tdee + 300
        p, c, f = 0.30, 0.45, 0.25
    elif goal == 'cut':
        target_calories = tdee - 400
        p, c, f = 0.40, 0.30, 0.30
    elif goal == 'maintain':
        target_calories = tdee
        p, c, f = 0.30, 0.40, 0.30
    else:
        target_calories = tdee
        p, c, f = 0.25, 0.45, 0.30
    if target_calories is None or (isinstance(target_calories, float) and target_calories != target_calories):
        return None
    return {
        'target_calories': int(round(target_calories)),
        'protein_g': int(round((target_calories * p) / 4)),
        'carbs_g':   int(round((target_calories * c) / 4)),
        'fat_g':     int(round((target_calories * f) / 9)),
    }


def load_user_data(filepath):
    df = pd.read_excel(filepath)
    col_map = {
        df.columns[1]: 'name',   df.columns[2]: 'gender',
        df.columns[5]: 'weight_raw', df.columns[6]: 'height_raw',
        df.columns[7]: 'goal_raw',   df.columns[8]: 'gym_days',
        df.columns[10]: 'gym_duration',
    }
    df = df.rename(columns=col_map)
    df['weight_kg']      = df['weight_raw'].apply(parse_weight_to_kg)
    df['height_cm']      = df['height_raw'].apply(parse_height_to_cm)
    df['goal']           = df['goal_raw'].apply(map_goal)
    df['gender_clean']   = df['gender'].apply(
        lambda x: 'female' if 'female' in str(x).lower() else 'male'
    )
    df['activity_factor'] = df.apply(
        lambda r: map_activity(r.get('gym_days'), r.get('gym_duration')), axis=1
    )
    df['tdee'] = df.apply(
        lambda r: calculate_tdee(r['weight_kg'], r['height_cm'],
                                  r['gender_clean'], 20, r['activity_factor']), axis=1
    )
    macro_data = df.apply(lambda r: calculate_macro_targets(r['tdee'], r['goal']), axis=1)
    df['target_calories'] = macro_data.apply(lambda x: x['target_calories'] if x else None)
    df['target_protein']  = macro_data.apply(lambda x: x['protein_g']       if x else None)
    df['target_carbs']    = macro_data.apply(lambda x: x['carbs_g']          if x else None)
    df['target_fat']      = macro_data.apply(lambda x: x['fat_g']            if x else None)

    df_clean = df.dropna(subset=['weight_kg', 'height_cm', 'tdee']).copy()
    print(f"✅ User data loaded: {len(df)} total → {len(df_clean)} valid after cleaning")
    print(f"   Goal distribution:\n{df_clean['goal'].value_counts().to_string()}")
    print(f"   Avg TDEE: {df_clean['tdee'].mean():.0f} kcal")
    return df_clean


if __name__ == '__main__':
    food  = load_food_data('../data/master_food.csv')
    users = load_user_data('../data/survey.xlsx')
    list_mess_schedule(food)

    print("\n--- Time-lock tests ---")
    for day, hour in [('Monday', 8), ('Monday', 10), ('Friday', 13), ('Sunday', 20)]:
        a = get_available_food(food, current_day=day, current_hour=hour)
        mess_count = len(a[a['Source'] == 'Mess'])
        print(f"  {day} {hour:02d}:xx → {mess_count} Mess items available")
