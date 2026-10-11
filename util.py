import re
import os
import numpy as np
import pandas as pd

def to_seconds(val):
    if val is None or pd.isna(val) or str(val).strip() == "":
        return 0.0
    if val == 0:
        return 0.0

    s = str(val)
    match = re.search(r'(\d+):(\d+):(\d+(?:\.\d+)?)', s)
    if match:
        h, m, sec = match.groups()
        return int(h) * 3600 + int(m) * 60 + float(sec)

    match = re.search(r'(\d+):(\d+(?:\.\d+)?)', s)
    if match:
        m, sec = match.groups()
        return int(m) * 60 + float(sec)

    return 0.0

FEATURE_COLUMNS = [
    'grid_position',
    'q2_seconds',
    'q3_seconds',
    'driver_form_last5',
    'constructor_form_last5',
    'circuit_avg_finish',
    'circuit_avg_points',
    'circuit_avg_gained_positions'
]

# Load reference dataset if available
CSV_PATH = "f1_data.csv"
if os.path.exists(CSV_PATH):
    df_f1 = pd.read_csv(CSV_PATH)
else:
    df_f1 = pd.DataFrame()

def build_features(
    driver_name: str,
    track_name: str,
    season: int,
    grid_position: int,
    constructor_name: str = None,
    q2_seconds: float = None,
    q3_seconds: float = None,
    driver_form_last5: float = None,
    constructor_form_last5: float = None,
    circuit_avg_finish: float = None,
    circuit_avg_points: float = None,
    circuit_avg_gained_positions: float = None,
    df: pd.DataFrame = None
) -> pd.DataFrame:
    """Build the exact 8-feature DataFrame expected by model_f1.joblib."""
    if df is None:
        df = df_f1

    driver_df = df[df['full_name'] == driver_name] if not df.empty else pd.DataFrame()
    track_df = driver_df[driver_df['race_name'] == track_name] if not driver_df.empty else pd.DataFrame()

    default_finish = float(df['finish_position'].median()) if not df.empty and 'finish_position' in df else 10.0
    default_points = float(df['circuit_avg_points'].median()) if not df.empty and 'circuit_avg_points' in df else 2.0

    # 1. Circuit stats
    if circuit_avg_finish is None:
        if not track_df.empty and 'circuit_avg_finish' in track_df:
            circuit_avg_finish = float(track_df['circuit_avg_finish'].iloc[-1])
        elif not driver_df.empty and 'circuit_avg_finish' in driver_df:
            circuit_avg_finish = float(driver_df['circuit_avg_finish'].median())
        else:
            circuit_avg_finish = default_finish

    if circuit_avg_points is None:
        if not track_df.empty and 'circuit_avg_points' in track_df:
            circuit_avg_points = float(track_df['circuit_avg_points'].iloc[-1])
        elif not driver_df.empty and 'circuit_avg_points' in driver_df:
            circuit_avg_points = float(driver_df['circuit_avg_points'].median())
        else:
            circuit_avg_points = default_points

    if circuit_avg_gained_positions is None:
        if not track_df.empty and 'circuit_avg_gained_positions' in track_df:
            circuit_avg_gained_positions = float(track_df['circuit_avg_gained_positions'].iloc[-1])
        else:
            circuit_avg_gained_positions = 0.0

    # 2. Driver form
    if driver_form_last5 is None:
        if not driver_df.empty and 'driver_form_last5' in driver_df:
            driver_form_last5 = float(driver_df['driver_form_last5'].iloc[-1])
        else:
            driver_form_last5 = default_finish

    # 3. Constructor form
    if constructor_name is None and not driver_df.empty and 'constructor_name' in driver_df:
        constructor_name = driver_df['constructor_name'].iloc[-1]

    if constructor_form_last5 is None:
        if constructor_name is not None and not df.empty and 'constructor_name' in df:
            const_df = df[df['constructor_name'] == constructor_name]
            if not const_df.empty and 'constructor_form_last5' in const_df:
                constructor_form_last5 = float(const_df['constructor_form_last5'].iloc[-1])
            else:
                constructor_form_last5 = default_finish
        else:
            constructor_form_last5 = default_finish

    # 4. Qualifying times
    if q2_seconds is None:
        if not track_df.empty and 'q2_seconds' in track_df:
            q2_seconds = float(track_df['q2_seconds'].iloc[-1])
        else:
            q2_seconds = 0.0

    if q3_seconds is None:
        if not track_df.empty and 'q3_seconds' in track_df:
            q3_seconds = float(track_df['q3_seconds'].iloc[-1])
        else:
            q3_seconds = 0.0

    row = {
        'grid_position': float(grid_position),
        'q2_seconds': float(q2_seconds),
        'q3_seconds': float(q3_seconds),
        'driver_form_last5': float(driver_form_last5),
        'constructor_form_last5': float(constructor_form_last5),
        'circuit_avg_finish': float(circuit_avg_finish),
        'circuit_avg_points': float(circuit_avg_points),
        'circuit_avg_gained_positions': float(circuit_avg_gained_positions)
    }

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)