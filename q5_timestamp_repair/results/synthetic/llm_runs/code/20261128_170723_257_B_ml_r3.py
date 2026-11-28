import datetime
import math
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def repair(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    n_rows = len(result)
    result["is_corrected"] = False

    time_format_regex = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")

    # Step 1: Detect case dates and format issues
    # Group by CaseID to process case by case
    cases = result.groupby("CaseID", sort=False)

    parsed_data = {}
    for case_id, group in cases:
        valid_dates = []
        for _, row in group.iterrows():
            val = str(row["Timestamp"]).strip() if pd.notna(row["Timestamp"]) else ""
            if time_format_regex.match(val):
                valid_dates.append(val[:10])
        # Find majority date
        if valid_dates:
            case_date = max(set(valid_dates), key=valid_dates.count)
        else:
            case_date = "2026-09-01"
        parsed_data[case_id] = case_date

    # Step 2: Check each case for swaps or invalid timestamps
    # Identify initial validity
    case_status = {}
    for case_id, group in cases:
        case_date = parsed_data[case_id]
        ts_list = []
        dt_list = []
        valid_mask = []
        for _, row in group.iterrows():
            val = str(row["Timestamp"]).strip() if pd.notna(row["Timestamp"]) else ""
            if time_format_regex.match(val) and val.startswith(case_date):
                try:
                    dt = datetime.datetime.fromisoformat(val)
                    dt_list.append(dt)
                    valid_mask.append(True)
                except Exception:
                    dt_list.append(None)
                    valid_mask.append(False)
            else:
                dt_list.append(None)
                valid_mask.append(False)
            ts_list.append(val)

        # Check for swapped pair
        # A swapped pair occurs when two valid timestamps are out of order,
        # but swapping them restores monotonic order.
        indices = list(group.index)
        m = len(indices)

        # Detect potential swap
        swap_found = False
        for i in range(m):
            for j in range(i + 1, m):
                if valid_mask[i] and valid_mask[j]:
                    if dt_list[i] > dt_list[j]:
                        # Try swapping
                        temp_dts = list(dt_list)
                        temp_dts[i], temp_dts[j] = temp_dts[j], temp_dts[i]
                        # Verify if temp_dts is non-decreasing for all valid entries
                        val_entries = [
                            (k, temp_dts[k]) for k in range(m) if temp_dts[k] is not None
                        ]
                        is_sorted = all(
                            val_entries[k][1] <= val_entries[k + 1][1]
                            for k in range(len(val_entries) - 1)
                        )
                        if is_sorted:
                            # Swap in result
                            orig_i_ts = result.at[indices[i], "Timestamp"]
                            orig_j_ts = result.at[indices[j], "Timestamp"]
                            result.at[indices[i], "Timestamp"] = orig_j_ts
                            result.at[indices[j], "Timestamp"] = orig_i_ts
                            result.at[indices[i], "is_corrected"] = True
                            result.at[indices[j], "is_corrected"] = True
                            dt_list[i], dt_list[j] = temp_dts[i], temp_dts[j]
                            swap_found = True
                            break
            if swap_found:
                break

        # Re-verify monotonic order after swap check
        # If any consecutive valid timestamps are still decreasing, mark the violating one invalid
        for i in range(1, m):
            if valid_mask[i] and valid_mask[i - 1]:
                if dt_list[i] < dt_list[i - 1]:
                    valid_mask[i] = False
                    dt_list[i] = None

        case_status[case_id] = {
            "indices": indices,
            "dt_list": dt_list,
            "valid_mask": valid_mask,
            "case_date": case_date,
        }

    # Step 3: Train ML model on valid consecutive activity transitions
    # Activity order: Register Claim -> Verify Documents -> Evaluate Claim -> Approve Claim -> Close Claim
    train_X = []
    train_y = []

    user_map = {"User_A": 0, "User_B": 1, "User_C": 2, "User_D": 3, "User_E": 4}
    act_map = {
        "Register Claim": 0,
        "Verify Documents": 1,
        "Evaluate Claim": 2,
        "Approve Claim": 3,
        "Close Claim": 4,
    }

    for case_id, data in case_status.items():
        indices = data["indices"]
        dt_list = data["dt_list"]
        for pos in range(1, len(indices)):
            if dt_list[pos] is not None and dt_list[pos - 1] is not None:
                duration = (dt_list[pos] - dt_list[pos - 1]).total_seconds()
                if 0 <= duration <= 86400:
                    row_curr = result.loc[indices[pos]]
                    u_curr = user_map.get(str(row_curr["User"]), 0)
                    c_curr = float(row_curr["Cost"])
                    act_curr = act_map.get(str(row_curr["Activity"]), pos)
                    train_X.append([pos, act_curr, u_curr, c_curr])
                    train_y.append(duration)

    if len(train_X) > 10:
        rf = RandomForestRegressor(n_estimators=50, random_state=42)
        rf.fit(train_X, train_y)
    else:
        rf = None

    # Step 4: Correct invalid / missing timestamps using ML predictions
    for case_id, data in case_status.items():
        indices = data["indices"]
        dt_list = data["dt_list"]
        case_date = data["case_date"]
        m = len(indices)

        # Predict typical step durations for this case
        pred_durations = []
        for pos in range(m):
            if pos == 0:
                pred_durations.append(0.0)
            else:
                row_curr = result.loc[indices[pos]]
                u_curr = user_map.get(str(row_curr["User"]), 0)
                c_curr = float(row_curr["Cost"])
                act_curr = act_map.get(str(row_curr["Activity"]), pos)
                if rf is not None:
                    pred_dur = rf.predict([[pos, act_curr, u_curr, c_curr]])[0]
                else:
                    pred_dur = 3600.0
                pred_durations.append(max(60.0, pred_dur))

        # Check if all dt_list are None
        if all(dt is None for dt in dt_list):
            base_dt = datetime.datetime.fromisoformat(f"{case_date}T09:00:00")
            dt_list[0] = base_dt
            for pos in range(1, m):
                dt_list[pos] = dt_list[pos - 1] + datetime.timedelta(
                    seconds=pred_durations[pos]
                )

        # Forward pass to fill from left valid
        for pos in range(1, m):
            if dt_list[pos] is None and dt_list[pos - 1] is not None:
                # If there is a later valid timestamp, distribute or step
                next_valid_idx = None
                for future in range(pos + 1, m):
                    if dt_list[future] is not None:
                        next_valid_idx = future
                        break
                if next_valid_idx is not None:
                    # Scale predictions to fit between pos-1 and next_valid_idx
                    total_pred = sum(
                        pred_durations[k] for k in range(pos, next_valid_idx + 1)
                    )
                    avail_sec = (
                        dt_list[next_valid_idx] - dt_list[pos - 1]
                    ).total_seconds()
                    if avail_sec > 0:
                        scale = avail_sec / total_pred if total_pred > 0 else 1.0
                        dt_list[pos] = dt_list[pos - 1] + datetime.timedelta(
                            seconds=pred_durations[pos] * scale
                        )
                    else:
                        dt_list[pos] = dt_list[pos - 1] + datetime.timedelta(seconds=60)
                else:
                    dt_list[pos] = dt_list[pos - 1] + datetime.timedelta(
                        seconds=pred_durations[pos]
                    )

        # Backward pass if the first elements were None
        for pos in range(m - 2, -1, -1):
            if dt_list[pos] is None and dt_list[pos + 1] is not None:
                dt_list[pos] = dt_list[pos + 1] - datetime.timedelta(
                    seconds=pred_durations[pos + 1]
                )

        # Update result dataframe
        for pos in range(m):
            idx = indices[pos]
            fixed_str = dt_list[pos].strftime("%Y-%m-%dT%H:%M:%S")
            orig_val = str(result.at[idx, "Timestamp"]).strip()
            if orig_val != fixed_str:
                result.at[idx, "Timestamp"] = fixed_str
                result.at[idx, "is_corrected"] = True

    return result