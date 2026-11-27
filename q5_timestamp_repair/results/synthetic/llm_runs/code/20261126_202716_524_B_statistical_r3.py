from collections import Counter
from datetime import datetime, date, time, timedelta
from itertools import combinations
import math
import re
import numpy as np
import pandas as pd


def repair(df: pd.DataFrame) -> pd.DataFrame:
    result_df = df.copy()

    def parse_iso(val):
        if pd.isna(val):
            return None
        s = str(val).strip()
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})$", s)
        if m:
            try:
                return datetime(
                    int(m.group(1)),
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                    int(m.group(5)),
                    int(m.group(6)),
                )
            except ValueError:
                return None
        return None

    def extract_date_str(val):
        if pd.isna(val):
            return None
        s = str(val).strip()
        m = re.match(r"^(\d{4}-\d{2}-\d{2})", s)
        if m:
            return m.group(1)
        return None

    def format_iso(dt):
        return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}"

    # Pre-parse timestamps
    raw_vals = [
        str(v).strip() if pd.notna(v) else "" for v in result_df["Timestamp"]
    ]
    parsed_dts = [parse_iso(v) for v in raw_vals]
    parsed_dates = [
        f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}" if dt else None
        for dt in parsed_dts
    ]
    is_valid_format = [dt is not None for dt in parsed_dts]

    # Determine calendar day for each case
    case_groups = result_df.groupby("CaseID", sort=False).indices
    case_dates = {}
    for case_id, indices in case_groups.items():
        dates = []
        for i in indices:
            if parsed_dates[i] is not None:
                dates.append(parsed_dates[i])
            else:
                d_str = extract_date_str(raw_vals[i])
                if d_str:
                    dates.append(d_str)
        if dates:
            counts = Counter(dates)
            top_date, _ = counts.most_common(1)[0]
            case_dates[case_id] = top_date
        else:
            case_dates[case_id] = "2026-09-01"

    # Compute step durations from clean events
    step_durations = {}
    all_durations = []

    for case_id, indices in case_groups.items():
        c_date = case_dates[case_id]
        idx_list = list(indices)
        for k in range(len(idx_list) - 1):
            i1, i2 = idx_list[k], idx_list[k + 1]
            if (
                is_valid_format[i1]
                and is_valid_format[i2]
                and parsed_dates[i1] == c_date
                and parsed_dates[i2] == c_date
            ):
                dur = (parsed_dts[i2] - parsed_dts[i1]).total_seconds()
                if dur > 0:
                    step_durations.setdefault(k, []).append(dur)
                    all_durations.append(dur)

    def robust_median(durations):
        if not durations:
            return 3600.0
        arr = np.array(durations, dtype=float)
        q1 = np.percentile(arr, 25)
        q3 = np.percentile(arr, 75)
        iqr = q3 - q1
        filtered = arr[(arr >= q1 - 1.5 * iqr) & (arr <= q3 + 1.5 * iqr)]
        if len(filtered) > 0:
            return float(np.median(filtered))
        return float(np.median(arr))

    overall_median = robust_median(all_durations)
    median_by_step = {k: robust_median(v) for k, v in step_durations.items()}

    def get_expected_duration(k):
        return median_by_step.get(k, overall_median)

    repaired_timestamps = [None] * len(result_df)
    is_corrected = [False] * len(result_df)

    # Process each case
    for case_id, indices in case_groups.items():
        idx_list = list(indices)
        n = len(idx_list)
        c_date_str = case_dates[case_id]
        c_year, c_month, c_day = [int(p) for p in c_date_str.split("-")]

        candidates = [None] * n
        date_correct = [False] * n

        for pos, row_idx in enumerate(idx_list):
            if is_valid_format[row_idx]:
                orig_dt = parsed_dts[row_idx]
                if parsed_dates[row_idx] == c_date_str:
                    candidates[pos] = orig_dt
                    date_correct[pos] = True
                else:
                    candidates[pos] = datetime(
                        c_year,
                        c_month,
                        c_day,
                        orig_dt.hour,
                        orig_dt.minute,
                        orig_dt.second,
                    )
                    date_correct[pos] = False

        # Find best increasing subsequence of original valid-date events
        v_orig = [p for p in range(n) if date_correct[p]]
        best_sub = []
        best_score = -1e9

        for r in range(len(v_orig), 0, -1):
            for sub in combinations(v_orig, r):
                increasing = True
                for k in range(len(sub) - 1):
                    if candidates[sub[k]] >= candidates[sub[k + 1]]:
                        increasing = False
                        break
                if not increasing:
                    continue

                score = len(sub) * 10000.0
                for k in range(len(sub) - 1):
                    u, v = sub[k], sub[k + 1]
                    act_dur = (candidates[v] - candidates[u]).total_seconds()
                    exp_dur = sum(get_expected_duration(j) for j in range(u, v))
                    score -= abs(act_dur - exp_dur) / (exp_dur + 1.0)

                if score > best_score:
                    best_score = score
                    best_sub = list(sub)

            if best_sub:
                break

        repaired_case = [None] * n
        for p in best_sub:
            repaired_case[p] = candidates[p]

        # Check candidate timestamps for events with wrong date
        fixed_positions = set(best_sub)
        for pos in range(n):
            if pos not in fixed_positions and candidates[pos] is not None:
                cand = candidates[pos]
                prev_pos = max(
                    [p for p in fixed_positions if p < pos], default=None
                )
                next_pos = min(
                    [p for p in fixed_positions if p > pos], default=None
                )

                valid_prev = True
                if prev_pos is not None:
                    dur_prev = (cand - repaired_case[prev_pos]).total_seconds()
                    exp_prev = sum(
                        get_expected_duration(j) for j in range(prev_pos, pos)
                    )
                    if dur_prev <= 0 or dur_prev > 3.0 * exp_prev + 3600:
                        valid_prev = False

                valid_next = True
                if next_pos is not None:
                    dur_next = (repaired_case[next_pos] - cand).total_seconds()
                    exp_next = sum(
                        get_expected_duration(j) for j in range(pos, next_pos)
                    )
                    if dur_next <= 0 or dur_next > 3.0 * exp_next + 3600:
                        valid_next = False

                if valid_prev and valid_next:
                    repaired_case[pos] = cand
                    fixed_positions.add(pos)

        # Impute missing/unresolved positions by interpolation/extrapolation
        resolved = sorted(fixed_positions)

        if not resolved:
            cur = datetime(c_year, c_month, c_day, 9, 0, 0)
            repaired_case[0] = cur
            for pos in range(1, n):
                dur = get_expected_duration(pos - 1)
                cur = cur + timedelta(seconds=round(dur))
                repaired_case[pos] = cur
        else:
            # Extrapolate backwards before first resolved
            first_res = resolved[0]
            for pos in range(first_res - 1, -1, -1):
                dur = get_expected_duration(pos)
                repaired_case[pos] = repaired_case[pos + 1] - timedelta(
                    seconds=round(dur)
                )

            # Extrapolate forwards after last resolved
            last_res = resolved[-1]
            for pos in range(last_res + 1, n):
                dur = get_expected_duration(pos - 1)
                repaired_case[pos] = repaired_case[pos - 1] + timedelta(
                    seconds=round(dur)
                )

            # Interpolate between resolved points
            for k in range(len(resolved) - 1):
                p_start = resolved[k]
                p_end = resolved[k + 1]
                gap = p_end - p_start
                if gap > 1:
                    t_start = repaired_case[p_start]
                    t_end = repaired_case[p_end]
                    tot_sec = (t_end - t_start).total_seconds()
                    exp_steps = [
                        get_expected_duration(j) for j in range(p_start, p_end)
                    ]
                    tot_exp = sum(exp_steps)

                    cum = 0.0
                    for step_idx, pos in enumerate(range(p_start + 1, p_end)):
                        cum += exp_steps[step_idx]
                        frac = (
                            cum / tot_exp if tot_exp > 0 else (step_idx + 1) / gap
                        )
                        repaired_case[pos] = t_start + timedelta(
                            seconds=round(tot_sec * frac)
                        )

        # Enforce strict monotonicity and format output
        for pos in range(1, n):
            if repaired_case[pos] <= repaired_case[pos - 1]:
                repaired_case[pos] = repaired_case[pos - 1] + timedelta(
                    seconds=1
                )

        for pos, row_idx in enumerate(idx_list):
            out_str = format_iso(repaired_case[pos])
            orig_str = raw_vals[row_idx]
            repaired_timestamps[row_idx] = out_str
            is_corrected[row_idx] = out_str != orig_str

    result_df["Timestamp"] = repaired_timestamps
    result_df["is_corrected"] = is_corrected
    return result_df