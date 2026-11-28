import re
import math
from datetime import datetime, timedelta, date
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def repair(df: pd.DataFrame) -> pd.DataFrame:
    res = df.copy()
    orig_timestamps = res['Timestamp'].fillna('').astype(str).copy()

    pattern = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$')

    def parse_dt(val):
        if not isinstance(val, str):
            return None
        s = val.strip()
        if len(s) != 19 or not pattern.match(s):
            return None
        try:
            return datetime.strptime(s, '%Y-%m-%dT%H:%M:%S')
        except Exception:
            return None

    # Determine global mode date across all validly formatted timestamps
    global_date_counts = {}
    valid_count = 0
    non_zero_seconds = 0

    for ts_str in orig_timestamps:
        dt = parse_dt(ts_str)
        if dt is not None:
            d = dt.date()
            global_date_counts[d] = global_date_counts.get(d, 0) + 1
            valid_count += 1
            if dt.second != 0:
                non_zero_seconds += 1

    global_mode_date = max(global_date_counts, key=global_date_counts.get) if global_date_counts else date(2026, 9, 1)
    all_seconds_zero = (non_zero_seconds == 0)

    # Process each case to detect invalid timestamps and resolve swaps
    case_parsed = {}
    is_swapped = {}

    for case_id, group in res.groupby('CaseID', sort=False):
        row_indices = group.index.tolist()
        dts = [parse_dt(orig_timestamps.loc[idx]) for idx in row_indices]

        # Determine case calendar day
        case_dates = [dt.date() for dt in dts if dt is not None]
        if case_dates:
            counts = {}
            for d in case_dates:
                counts[d] = counts.get(d, 0) + 1
            case_date = max(counts, key=counts.get)
        else:
            case_date = global_mode_date

        # Mark timestamps on wrong date/year as invalid
        for i in range(len(dts)):
            if dts[i] is not None and dts[i].date() != case_date:
                dts[i] = None

        # Check for swapped timestamps
        valid_pos = [i for i, dt in enumerate(dts) if dt is not None]
        swapped = False

        if len(valid_pos) >= 2:
            is_increasing = all(dts[valid_pos[m]] < dts[valid_pos[m+1]] for m in range(len(valid_pos) - 1))
            if not is_increasing:
                # Try swapping any pair in valid_pos
                for a_idx in range(len(valid_pos)):
                    for b_idx in range(a_idx + 1, len(valid_pos)):
                        i, j = valid_pos[a_idx], valid_pos[b_idx]
                        if dts[i] > dts[j]:
                            test_dts = list(dts)
                            test_dts[i], test_dts[j] = test_dts[j], test_dts[i]
                            if all(test_dts[valid_pos[m]] < test_dts[valid_pos[m+1]] for m in range(len(valid_pos) - 1)):
                                dts = test_dts
                                is_swapped[row_indices[i]] = True
                                is_swapped[row_indices[j]] = True
                                swapped = True
                                break
                    if swapped:
                        break

        # If not strictly increasing after swap check, find maximal strictly increasing subset
        valid_pos = [i for i, dt in enumerate(dts) if dt is not None]
        if len(valid_pos) >= 2:
            is_increasing = all(dts[valid_pos[m]] < dts[valid_pos[m+1]] for m in range(len(valid_pos) - 1))
            if not is_increasing:
                n = len(valid_pos)
                subsets = []
                for mask in range(1, 1 << n):
                    sub = [valid_pos[b] for b in range(n) if (mask >> b) & 1]
                    if all(dts[sub[m]] < dts[sub[m+1]] for m in range(len(sub) - 1)):
                        durations = [(dts[sub[m+1]] - dts[sub[m]]).total_seconds() for m in range(len(sub) - 1)]
                        diff_penalty = sum(abs(d - 3600) for d in durations)
                        subsets.append((len(sub), -diff_penalty, sub))
                if subsets:
                    best_sub = set(max(subsets, key=lambda x: (x[0], x[1]))[2])
                    for i in valid_pos:
                        if i not in best_sub:
                            dts[i] = None

        for i, idx in enumerate(row_indices):
            case_parsed[idx] = dts[i]

    # Prepare transitions for ML duration model
    transitions = []
    for case_id, group in res.groupby('CaseID', sort=False):
        row_indices = group.index.tolist()
        for k in range(len(row_indices) - 1):
            idx_from, idx_to = row_indices[k], row_indices[k+1]
            dt_from, dt_to = case_parsed[idx_from], case_parsed[idx_to]
            is_clean = (
                dt_from is not None and dt_to is not None
                and not is_swapped.get(idx_from, False) and not is_swapped.get(idx_to, False)
                and (dt_to > dt_from)
            )
            duration = (dt_to - dt_from).total_seconds() if is_clean else np.nan
            transitions.append({
                'idx_from': idx_from,
                'idx_to': idx_to,
                'pos': k,
                'activity_from': group.loc[idx_from, 'Activity'],
                'activity_to': group.loc[idx_to, 'Activity'],
                'user_from': group.loc[idx_from, 'User'],
                'user_to': group.loc[idx_to, 'User'],
                'cost_from': group.loc[idx_from, 'Cost'],
                'cost_to': group.loc[idx_to, 'Cost'],
                'cost_diff': group.loc[idx_to, 'Cost'] - group.loc[idx_from, 'Cost'],
                'duration': duration,
                'is_clean': is_clean
            })

    trans_df = pd.DataFrame(transitions)
    feature_cols = ['pos', 'activity_from', 'activity_to', 'user_from', 'user_to', 'cost_from', 'cost_to', 'cost_diff']
    X = pd.get_dummies(trans_df[feature_cols], drop_first=False)

    train_mask = trans_df['is_clean'] & (trans_df['duration'] > 0) & (trans_df['duration'] < 86400)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X[train_mask], trans_df.loc[train_mask, 'duration'])
    trans_df['pred_duration'] = rf.predict(X)

    # Rebuild invalid timestamps using predicted durations
    pred_dict = {(row['idx_from'], row['idx_to']): row['pred_duration'] for _, row in trans_df.iterrows()}

    for case_id, group in res.groupby('CaseID', sort=False):
        row_indices = group.index.tolist()
        n_rows = len(row_indices)
        dts = [case_parsed[idx] for idx in row_indices]

        valid_dates = [dt.date() for dt in dts if dt is not None]
        case_date = valid_dates[0] if valid_dates else global_mode_date

        pred_durs = [pred_dict.get((row_indices[k], row_indices[k+1]), 3600.0) for k in range(n_rows - 1)]

        valid_indices = [i for i, dt in enumerate(dts) if dt is not None]
        invalid_indices = [i for i, dt in enumerate(dts) if dt is None]

        if invalid_indices and valid_indices:
            for m in invalid_indices:
                prev_candidates = [v for v in valid_indices if v < m]
                next_candidates = [v for v in valid_indices if v > m]
                prev_i = max(prev_candidates) if prev_candidates else None
                next_i = min(next_candidates) if next_candidates else None

                if prev_i is not None and next_i is not None:
                    t_span = (dts[next_i] - dts[prev_i]).total_seconds()
                    d_span = sum(pred_durs[k] for k in range(prev_i, next_i))
                    d_to_m = sum(pred_durs[k] for k in range(prev_i, m))
                    sec = t_span * (d_to_m / d_span) if d_span > 0 else t_span * 0.5
                    if all_seconds_zero:
                        sec = round(sec / 60.0) * 60
                        sec = max(60, min(int(t_span) - 60, sec))
                    else:
                        sec = round(sec)
                        sec = max(1, min(int(t_span) - 1, sec))
                    dts[m] = dts[prev_i] + timedelta(seconds=sec)
                elif prev_i is not None:
                    d_from_prev = sum(pred_durs[k] for k in range(prev_i, m))
                    sec = round(d_from_prev / 60.0) * 60 if all_seconds_zero else round(d_from_prev)
                    dts[m] = dts[prev_i] + timedelta(seconds=sec)
                elif next_i is not None:
                    d_to_next = sum(pred_durs[k] for k in range(m, next_i))
                    sec = round(d_to_next / 60.0) * 60 if all_seconds_zero else round(d_to_next)
                    dts[m] = dts[next_i] - timedelta(seconds=sec)

                # Clamp to case date boundaries if needed
                if dts[m].date() != case_date:
                    dts[m] = datetime.combine(case_date, dts[m].time())

        for i, idx in enumerate(row_indices):
            res.loc[idx, 'Timestamp'] = dts[i].strftime('%Y-%m-%dT%H:%M:%S')

    res['is_corrected'] = res['Timestamp'] != orig_timestamps
    return res