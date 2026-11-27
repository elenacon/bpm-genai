import datetime
import math
import re
import numpy as np
import pandas as pd


def repair(df: pd.DataFrame) -> pd.DataFrame:
    res = df.copy()
    n_rows = len(res)
    if n_rows == 0:
        res["is_corrected"] = pd.Series(dtype=bool)
        return res

    def parse_full_ts(val):
        if pd.isna(val):
            return None
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})$", str(val).strip())
        if not m:
            return None
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        try:
            return datetime.datetime(y, mo, d, h, mi, s)
        except ValueError:
            return None

    def parse_date(val):
        if pd.isna(val):
            return None
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", str(val).strip())
        if not m:
            return None
        y, mo, d = (int(x) for x in m.groups())
        try:
            if 2000 <= y <= 2100:
                return datetime.date(y, mo, d)
        except ValueError:
            pass
        return None

    def calc_median(lst):
        if not lst:
            return 3600.0
        s = sorted(lst)
        m = len(s)
        if m % 2 == 1:
            return float(s[m // 2])
        return float((s[m // 2 - 1] + s[m // 2]) / 2.0)

    def calc_iqr(lst):
        if len(lst) < 4:
            return 600.0
        s = sorted(lst)
        m = len(s)
        q25 = s[int(0.25 * m)]
        q75 = s[int(0.75 * m)]
        iqr = float(q75 - q25)
        return iqr if iqr > 0 else 600.0

    # Step 1: Identify calendar date for each case
    case_dates = {}
    all_valid_dates = []
    case_groups = []

    for case_id, group_df in res.groupby("CaseID", sort=False):
        indices = group_df.index.tolist()
        case_groups.append((case_id, indices))
        date_counts = {}
        for idx in indices:
            d = parse_date(res.at[idx, "Timestamp"])
            if d:
                date_counts[d] = date_counts.get(d, 0) + 1
                all_valid_dates.append(d)
        if date_counts:
            case_dates[case_id] = max(date_counts, key=date_counts.get)

    if all_valid_dates:
        global_counts = {}
        for d in all_valid_dates:
            global_counts[d] = global_counts.get(d, 0) + 1
        global_default_date = max(global_counts, key=global_counts.get)
    else:
        global_default_date = datetime.date(2026, 9, 1)

    for case_id, _ in case_groups:
        if case_id not in case_dates:
            case_dates[case_id] = global_default_date

    # Step 2: Compute robust transition duration statistics
    step_durations = {}
    all_durations = []

    for case_id, indices in case_groups:
        c_date = case_dates[case_id]
        parsed_times = []
        is_clean_case = True

        for idx in indices:
            raw_val = res.at[idx, "Timestamp"]
            dt_val = parse_full_ts(raw_val)
            if dt_val is None or dt_val.date() != c_date:
                is_clean_case = False
                break
            parsed_times.append(dt_val)

        if is_clean_case and len(parsed_times) > 1:
            strictly_increasing = all(
                parsed_times[k] < parsed_times[k + 1]
                for k in range(len(parsed_times) - 1)
            )
            reasonable_durations = all(
                60 <= (parsed_times[k + 1] - parsed_times[k]).total_seconds() <= 14400
                for k in range(len(parsed_times) - 1)
            )
            if strictly_increasing and reasonable_durations:
                for k in range(len(parsed_times) - 1):
                    dur = (parsed_times[k + 1] - parsed_times[k]).total_seconds()
                    step_durations.setdefault(k, []).append(dur)
                    all_durations.append(dur)

    overall_median = calc_median(all_durations)
    overall_iqr = calc_iqr(all_durations)

    transition_medians = {}
    transition_iqrs = {}
    for k, durs in step_durations.items():
        if durs:
            transition_medians[k] = calc_median(durs)
            transition_iqrs[k] = calc_iqr(durs)

    def get_med(step_idx):
        return transition_medians.get(step_idx, overall_median)

    def get_iqr(step_idx):
        return transition_iqrs.get(step_idx, overall_iqr)

    # Step 3: Repair timestamps per case
    corrected_timestamps = {}
    is_corrected = {}

    for case_id, indices in case_groups:
        c_date = case_dates[case_id]
        n = len(indices)
        raw_vals = [res.at[idx, "Timestamp"] for idx in indices]

        cand_times = [None] * n
        is_intact = [False] * n

        for i, val in enumerate(raw_vals):
            dt_val = parse_full_ts(val)
            if dt_val is not None:
                if dt_val.date() == c_date:
                    is_intact[i] = True
                    cand_times[i] = dt_val
                else:
                    cand_times[i] = datetime.datetime(
                        c_date.year, c_date.month, c_date.day,
                        dt_val.hour, dt_val.minute, dt_val.second
                    )

        cand_indices = [i for i in range(n) if cand_times[i] is not None]

        # Generate all subsets of candidates without external libraries
        subsets = [[]]
        for c_idx in cand_indices:
            subsets += [sub + [c_idx] for sub in subsets]

        best_s = []
        best_score = (-1, -1, -float("inf"))

        for s in subsets:
            if not s:
                continue
            # Check strict monotonicity
            if not all(cand_times[s[j]] < cand_times[s[j + 1]] for j in range(len(s) - 1)):
                continue
            # Check non-negative spacing
            if not all((cand_times[s[j + 1]] - cand_times[s[j]]).total_seconds() >= (s[j + 1] - s[j]) * 10 for j in range(len(s) - 1)):
                continue

            num_intact = sum(1 for idx in s if is_intact[idx])
            total_size = len(s)

            penalty = 0.0
            for j in range(len(s) - 1):
                u, v = s[j], s[j + 1]
                act_sec = (cand_times[v] - cand_times[u]).total_seconds()
                exp_sec = sum(get_med(k) for k in range(u, v))
                exp_iqr = math.sqrt(sum(get_iqr(k) ** 2 for k in range(u, v)))
                if exp_iqr <= 0:
                    exp_iqr = 60.0
                penalty += abs(act_sec - exp_sec) / exp_iqr

            score = (num_intact, total_size, -penalty)
            if score > best_score:
                best_score = score
                best_s = s

        final_dt = [None] * n

        if not best_s:
            cur = datetime.datetime(c_date.year, c_date.month, c_date.day, 9, 0, 0)
            for i in range(n):
                final_dt[i] = cur
                cur = cur + datetime.timedelta(seconds=round(get_med(i)))
        else:
            for idx in best_s:
                final_dt[idx] = cand_times[idx]

            # Interpolate gaps
            for a in range(len(best_s) - 1):
                u = best_s[a]
                v = best_s[a + 1]
                if v - u > 1:
                    total_time = (final_dt[v] - final_dt[u]).total_seconds()
                    exp_total = sum(get_med(k) for k in range(u, v))
                    if exp_total <= 0:
                        exp_total = 1.0
                    for k in range(u + 1, v):
                        exp_prefix = sum(get_med(j) for j in range(u, k))
                        frac = exp_prefix / exp_total
                        offset = round(frac * total_time)
                        final_dt[k] = final_dt[u] + datetime.timedelta(seconds=offset)

            # Extrapolate prefix
            s0 = best_s[0]
            for k in range(s0 - 1, -1, -1):
                offset = sum(get_med(j) for j in range(k, s0))
                final_dt[k] = final_dt[s0] - datetime.timedelta(seconds=round(offset))

            # Extrapolate suffix
            s_last = best_s[-1]
            for k in range(s_last + 1, n):
                offset = sum(get_med(j) for j in range(s_last, k))
                final_dt[k] = final_dt[s_last] + datetime.timedelta(seconds=round(offset))

        # Enforce boundaries within the single calendar day
        min_dt = datetime.datetime(c_date.year, c_date.month, c_date.day, 0, 0, 1)
        max_dt = datetime.datetime(c_date.year, c_date.month, c_date.day, 23, 59, 59)

        if final_dt[0] < min_dt:
            shift = min_dt - final_dt[0]
            for k in range(n):
                final_dt[k] += shift

        if final_dt[-1] > max_dt:
            shift = final_dt[-1] - max_dt
            for k in range(n):
                final_dt[k] -= shift

        for k in range(1, n):
            if final_dt[k] <= final_dt[k - 1]:
                final_dt[k] = final_dt[k - 1] + datetime.timedelta(seconds=1)

        for i, row_idx in enumerate(indices):
            dt_item = final_dt[i]
            new_str = f"{dt_item.year:04d}-{dt_item.month:02d}-{dt_item.day:02d}T{dt_item.hour:02d}:{dt_item.minute:02d}:{dt_item.second:02d}"
            raw_str = str(raw_vals[i]).strip() if pd.notna(raw_vals[i]) else ""
            corrected_timestamps[row_idx] = new_str
            is_corrected[row_idx] = (new_str != raw_str)

    res["Timestamp"] = [corrected_timestamps[i] for i in res.index]
    res["is_corrected"] = [is_corrected[i] for i in res.index]
    return res