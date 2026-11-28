import datetime
import math
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def repair(df: pd.DataFrame) -> pd.DataFrame:
    res_df = df.copy()
    res_df["is_corrected"] = False

    def parse_iso(val):
        if not isinstance(val, str) or pd.isna(val):
            return None
        if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$", val):
            return None
        try:
            return datetime.datetime.strptime(val, "%Y-%m-%dT%H:%M:%S")
        except Exception:
            return None

    def get_subsets(lst):
        result = [[]]
        for elem in lst:
            result += [sub + [elem] for sub in result]
        return result

    cases_data = []

    # First pass: Detection of wrong / swapped timestamps per case
    for case_id, group in res_df.groupby("CaseID", sort=False):
        row_indices = group.index.tolist()
        n = len(row_indices)
        raw_ts = [group.loc[idx, "Timestamp"] for idx in row_indices]
        parsed = [parse_iso(ts) for ts in raw_ts]

        # Determine the case's true calendar day
        valid_dates = [dt.date() for dt in parsed if dt is not None]
        if valid_dates:
            case_date = max(set(valid_dates), key=valid_dates.count)
        else:
            case_date = datetime.date(2026, 9, 1)

        # Invalidate timestamps with mismatched date
        for i in range(n):
            if parsed[i] is not None and parsed[i].date() != case_date:
                parsed[i] = None

        is_corrected_flag = [False] * n
        is_clean_original = [False] * n

        valid_idx = [i for i in range(n) if parsed[i] is not None]

        # Check strict monotonicity
        is_strictly_increasing = all(
            parsed[valid_idx[m]] < parsed[valid_idx[m + 1]]
            for m in range(len(valid_idx) - 1)
        )

        if not is_strictly_increasing:
            # Check if a single swap fixes the monotonicity
            swap_found = False
            for j_pos in range(len(valid_idx)):
                for k_pos in range(j_pos + 1, len(valid_idx)):
                    j, k = valid_idx[j_pos], valid_idx[k_pos]
                    test_parsed = list(parsed)
                    test_parsed[j], test_parsed[k] = (
                        test_parsed[k],
                        test_parsed[j],
                    )
                    if all(
                        test_parsed[valid_idx[m]] < test_parsed[valid_idx[m + 1]]
                        for m in range(len(valid_idx) - 1)
                    ):
                        parsed[j], parsed[k] = test_parsed[j], test_parsed[k]
                        is_corrected_flag[j] = True
                        is_corrected_flag[k] = True
                        swap_found = True
                        break
                if swap_found:
                    break

            if not swap_found:
                # If no swap resolved it, find the Longest Increasing Subsequence
                subsets = get_subsets(valid_idx)
                inc_subsets = [
                    s
                    for s in subsets
                    if len(s) > 0
                    and all(
                        parsed[s[m]] < parsed[s[m + 1]]
                        for m in range(len(s) - 1)
                    )
                ]
                if inc_subsets:
                    best_subset = max(
                        inc_subsets,
                        key=lambda s: (
                            len(s),
                            (parsed[s[-1]] - parsed[s[0]]).total_seconds(),
                        ),
                    )
                else:
                    best_subset = []

                for i in valid_idx:
                    if i not in best_subset:
                        parsed[i] = None
                        is_corrected_flag[i] = True

        for i in range(n):
            if parsed[i] is not None and not is_corrected_flag[i]:
                is_clean_original[i] = True

        cases_data.append(
            {
                "case_id": case_id,
                "row_indices": row_indices,
                "group": group,
                "parsed": parsed,
                "case_date": case_date,
                "is_corrected_flag": is_corrected_flag,
                "is_clean_original": is_clean_original,
            }
        )

    # Feature extraction for ML model on consecutive transitions
    features = []
    durations = []
    is_clean_trans = []

    for c_idx, c_info in enumerate(cases_data):
        group = c_info["group"]
        parsed = c_info["parsed"]
        clean_orig = c_info["is_clean_original"]
        n = len(group)

        for i in range(1, n):
            row_prev = group.iloc[i - 1]
            row_curr = group.iloc[i]
            features.append(
                {
                    "pos": i,
                    "cost": float(row_curr["Cost"]),
                    "prev_cost": float(row_prev["Cost"]),
                    "activity": row_curr["Activity"],
                    "prev_activity": row_prev["Activity"],
                    "user": row_curr["User"],
                    "prev_user": row_prev["User"],
                }
            )

            is_clean = clean_orig[i - 1] and clean_orig[i]
            is_clean_trans.append(is_clean)
            if is_clean:
                dur = (parsed[i] - parsed[i - 1]).total_seconds()
                durations.append(dur)
            else:
                durations.append(np.nan)

    feat_df = pd.DataFrame(features)
    X = pd.get_dummies(
        feat_df,
        columns=["activity", "prev_activity", "user", "prev_user"],
        drop_first=False,
    ).astype(float)
    y = np.array(durations)
    clean_mask = np.array(is_clean_trans)

    # Train RandomForestRegressor on clean transitions
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X[clean_mask], y[clean_mask])
    all_preds = rf.predict(X)

    # Rebuild invalid timestamps using valid neighbours and ML predictions
    trans_offset = 0
    for c_idx, c_info in enumerate(cases_data):
        group = c_info["group"]
        parsed = c_info["parsed"]
        case_date = c_info["case_date"]
        is_corrected_flag = c_info["is_corrected_flag"]
        row_indices = c_info["row_indices"]
        n = len(row_indices)

        pred_d = {}
        for i in range(1, n):
            pred_d[i] = max(1.0, float(all_preds[trans_offset + (i - 1)]))
        trans_offset += n - 1

        valid_pos = [i for i in range(n) if parsed[i] is not None]

        # Rebuild preceding missing timestamps
        first_val = valid_pos[0]
        for j in range(first_val - 1, -1, -1):
            sec = round(pred_d[j + 1])
            new_dt = parsed[j + 1] - datetime.timedelta(seconds=sec)
            if new_dt.date() < case_date:
                new_dt = datetime.datetime.combine(
                    case_date, datetime.time(0, 0, 0)
                ) + datetime.timedelta(seconds=max(1, j + 1))
            parsed[j] = new_dt
            is_corrected_flag[j] = True

        # Rebuild trailing missing timestamps
        last_val = valid_pos[-1]
        for j in range(last_val + 1, n):
            sec = round(pred_d[j])
            new_dt = parsed[j - 1] + datetime.timedelta(seconds=sec)
            if new_dt.date() > case_date:
                new_dt = datetime.datetime.combine(
                    case_date, datetime.time(23, 59, 59)
                ) - datetime.timedelta(seconds=max(1, n - j))
            parsed[j] = new_dt
            is_corrected_flag[j] = True

        # Rebuild interior missing timestamps between valid anchors
        valid_pos = [i for i in range(n) if parsed[i] is not None]
        for v_idx in range(len(valid_pos) - 1):
            L = valid_pos[v_idx]
            R = valid_pos[v_idx + 1]
            if R - L > 1:
                actual_span = (parsed[R] - parsed[L]).total_seconds()
                pred_span = sum(pred_d[j] for j in range(L + 1, R + 1))
                for j in range(L + 1, R):
                    cum_pred = sum(pred_d[m] for m in range(L + 1, j + 1))
                    offset = (
                        round(actual_span * cum_pred / pred_span)
                        if pred_span > 0
                        else 0
                    )
                    dt_candidate = parsed[L] + datetime.timedelta(seconds=offset)
                    min_allowed = parsed[j - 1] + datetime.timedelta(seconds=1)
                    max_allowed = parsed[R] - datetime.timedelta(seconds=(R - j))
                    if dt_candidate < min_allowed:
                        dt_candidate = min_allowed
                    if dt_candidate > max_allowed:
                        dt_candidate = max_allowed
                    parsed[j] = dt_candidate
                    is_corrected_flag[j] = True

        # Write corrected values to output dataframe
        for i in range(n):
            ridx = row_indices[i]
            if is_corrected_flag[i]:
                res_df.loc[ridx, "Timestamp"] = parsed[i].strftime(
                    "%Y-%m-%dT%H:%M:%S"
                )
                res_df.loc[ridx, "is_corrected"] = True
            else:
                res_df.loc[ridx, "is_corrected"] = False

    return res_df