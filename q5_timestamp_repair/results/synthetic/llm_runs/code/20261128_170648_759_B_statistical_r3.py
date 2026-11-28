import itertools
import math
import re
from datetime import datetime
import numpy as np
import pandas as pd


def repair(df: pd.DataFrame) -> pd.DataFrame:
    result_df = df.copy()

    # Pre-parse timestamps to identify dates, times, and formatting across dataset
    ts_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2}):(\d{2})$")
    date_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})")

    all_dates = []
    for ts in result_df["Timestamp"]:
        if isinstance(ts, str):
            m = date_pattern.match(ts.strip())
            if m:
                all_dates.append(m.group(1))

    if all_dates:
        vals, counts = np.unique(all_dates, return_counts=True)
        global_date_mode = vals[np.argmax(counts)]
    else:
        global_date_mode = "2026-09-01"

    # Step 1: Compute robust statistics (median durations) for activity transitions
    durations = {0: [], 1: [], 2: [], 3: []}

    for _, group in result_df.groupby("CaseID", sort=False):
        ts_list = group["Timestamp"].tolist()
        times = []
        dates = []
        for ts in ts_list:
            if isinstance(ts, str):
                m = ts_pattern.match(ts.strip())
                if m:
                    d_str, h, mi, s = (
                        m.group(1),
                        int(m.group(2)),
                        int(m.group(3)),
                        int(m.group(4)),
                    )
                    times.append(h * 3600 + mi * 60 + s)
                    dates.append(d_str)
                else:
                    times.append(None)
                    dates.append(None)
            else:
                times.append(None)
                dates.append(None)

        valid_dates = [d for d in dates if d is not None]
        if valid_dates:
            vals, counts = np.unique(valid_dates, return_counts=True)
            c_date = vals[np.argmax(counts)]
        else:
            c_date = global_date_mode

        for k in range(min(4, len(times) - 1)):
            if times[k] is not None and times[k + 1] is not None:
                if dates[k] == c_date and dates[k + 1] == c_date:
                    diff = times[k + 1] - times[k]
                    if 60 <= diff <= 18000:
                        durations[k].append(diff)

    median_dur = {}
    for k in range(4):
        if len(durations[k]) > 0:
            median_dur[k] = float(np.median(durations[k]))
        else:
            median_dur[k] = 3600.0

    # Step 2: Repair each case
    corrected_timestamps = []
    is_corrected_flags = []

    for _, group in result_df.groupby("CaseID", sort=False):
        raw_ts = [
            ts if isinstance(ts, str) else "" for ts in group["Timestamp"].tolist()
        ]
        n_rows = len(raw_ts)

        dates = []
        time_sec = []
        time_str = []
        has_full_format = []

        for ts in raw_ts:
            m = ts_pattern.match(ts.strip())
            if m:
                d_str, h, mi, s = (
                    m.group(1),
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                )
                dates.append(d_str)
                time_sec.append(h * 3600 + mi * 60 + s)
                time_str.append(f"{h:02d}:{mi:02d}:{s:02d}")
                has_full_format.append(True)
            else:
                dates.append(None)
                time_sec.append(None)
                time_str.append(None)
                has_full_format.append(False)

        # Determine single calendar day for this case
        valid_dates = [
            d
            for ts in raw_ts
            if (m := date_pattern.match(ts.strip()))
            for d in [m.group(1)]
        ]
        if valid_dates:
            vals, counts = np.unique(valid_dates, return_counts=True)
            c_date = vals[np.argmax(counts)]
        else:
            c_date = global_date_mode

        # Step 2a: Detect and repair swapped pairs
        V_indices = [i for i in range(n_rows) if has_full_format[i]]
        has_inversion = any(
            time_sec[V_indices[a]] > time_sec[V_indices[b]]
            for a in range(len(V_indices))
            for b in range(a + 1, len(V_indices))
        )

        swapped_pair = None
        if has_inversion:
            swap_candidates = []
            for i_idx in range(len(V_indices)):
                for j_idx in range(i_idx + 1, len(V_indices)):
                    i, j = V_indices[i_idx], V_indices[j_idx]
                    if time_sec[i] > time_sec[j]:
                        test_sec = list(time_sec)
                        test_sec[i], test_sec[j] = test_sec[j], test_sec[i]

                        # Check if test_sec is strictly increasing and plausible
                        valid_swap = True
                        score = 0.0
                        for idx in range(len(V_indices) - 1):
                            a, b = V_indices[idx], V_indices[idx + 1]
                            diff = test_sec[b] - test_sec[a]
                            if not (60 * (b - a) <= diff <= 18000 * (b - a)):
                                valid_swap = False
                                break
                            exp_dur = sum(median_dur.get(r, 3600.0) for r in range(a, b))
                            score += abs(diff - exp_dur)

                        if valid_swap:
                            swap_candidates.append((score, (i, j)))

            if swap_candidates:
                swap_candidates.sort(key=lambda x: x[0])
                swapped_pair = swap_candidates[0][1]
                i, j = swapped_pair
                time_sec[i], time_sec[j] = time_sec[j], time_sec[i]
                time_str[i], time_str[j] = time_str[j], time_str[i]
                dates[i], dates[j] = dates[j], dates[i]

        swapped_indices = set(swapped_pair) if swapped_pair else set()

        # Step 2b: Find the best monotonic subset of valid events
        best_S = []
        for size in range(len(V_indices), 0, -1):
            candidates = []
            for sub in itertools.combinations(V_indices, size):
                valid = True
                sub_score = 0.0
                for idx in range(len(sub) - 1):
                    a, b = sub[idx], sub[idx + 1]
                    diff = time_sec[b] - time_sec[a]
                    if not (60 * (b - a) <= diff <= 18000 * (b - a)):
                        valid = False
                        break
                    exp_dur = sum(median_dur.get(r, 3600.0) for r in range(a, b))
                    sub_score += abs(diff - exp_dur)
                if valid:
                    candidates.append((sub_score, sub))
            if candidates:
                candidates.sort(key=lambda x: x[0])
                best_S = list(candidates[0][1])
                break

        S_set = set(best_S)

        # Step 2c: Impute any missing, truncated, or invalid events by interpolation
        final_time_sec = [0.0] * n_rows
        for k in range(n_rows):
            if k in S_set:
                final_time_sec[k] = float(time_sec[k])
            else:
                before = [x for x in best_S if x < k]
                after = [x for x in best_S if x > k]
                a = max(before) if before else None
                b = min(after) if after else None

                if a is not None and b is not None:
                    e_total = sum(median_dur.get(r, 3600.0) for r in range(a, b))
                    e_k = sum(median_dur.get(r, 3600.0) for r in range(a, k))
                    frac = e_k / e_total if e_total > 0 else 0.5
                    final_time_sec[k] = time_sec[a] + frac * (time_sec[b] - time_sec[a])
                elif a is None and b is not None:
                    final_time_sec[k] = time_sec[b] - sum(
                        median_dur.get(r, 3600.0) for r in range(k, b)
                    )
                elif a is not None and b is None:
                    final_time_sec[k] = time_sec[a] + sum(
                        median_dur.get(r, 3600.0) for r in range(a, k)
                    )
                else:
                    final_time_sec[k] = 32400.0 + sum(
                        median_dur.get(r, 3600.0) for r in range(0, k)
                    )

        # Step 2d: Construct final timestamps and is_corrected flags
        for k in range(n_rows):
            if k in S_set and k not in swapped_indices and dates[k] == c_date:
                # Perfectly valid original timestamp: keep unchanged
                new_ts_str = raw_ts[k]
                corrected_timestamps.append(new_ts_str)
                is_corrected_flags.append(False)
            elif k in S_set and k not in swapped_indices and dates[k] != c_date:
                # Only the date was wrong; keep exact original HH:MM:SS
                new_ts_str = f"{c_date}T{time_str[k]}"
                corrected_timestamps.append(new_ts_str)
                is_corrected_flags.append(True)
            elif k in swapped_indices:
                # Swapped timestamp
                new_ts_str = f"{c_date}T{time_str[k]}"
                corrected_timestamps.append(new_ts_str)
                is_corrected_flags.append(True)
            else:
                # Imputed by interpolation
                sec_val = int(round(final_time_sec[k]))
                sec_val = max(0, min(86399, sec_val))
                hh = sec_val // 3600
                mi = (sec_val % 3600) // 60
                ss = sec_val % 60
                new_ts_str = f"{c_date}T{hh:02d}:{mi:02d}:{ss:02d}"
                corrected_timestamps.append(new_ts_str)
                is_corrected_flags.append(True)

    result_df["Timestamp"] = corrected_timestamps
    result_df["is_corrected"] = is_corrected_flags

    return result_df