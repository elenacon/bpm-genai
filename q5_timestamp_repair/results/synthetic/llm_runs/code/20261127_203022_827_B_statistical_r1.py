import datetime
import math
import re
import numpy as np
import pandas as pd


def repair(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()

    # Activity mapping and order
    activity_order = [
        "Register Claim",
        "Verify Documents",
        "Evaluate Claim",
        "Approve Claim",
        "Close Claim",
    ]
    act_to_pos = {act: i for i, act in enumerate(activity_order)}

    full_ts_regex = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
    date_regex = re.compile(r"\d{4}-\d{2}-\d{2}")

    # Pass 1: Learn transition durations (median & IQR) from clean cases
    clean_deltas = {0: [], 1: [], 2: [], 3: []}

    for _, group in df_out.groupby("CaseID", sort=False):
        if len(group) != 5:
            continue

        raw_tss = [
            str(x).strip() if pd.notna(x) and str(x).strip() not in ("nan", "None", "NaT") else ""
            for x in group["Timestamp"]
        ]

        dates = [date_regex.search(ts).group(0) for ts in raw_tss if date_regex.search(ts)]
        if not dates:
            continue
        case_date_str = max(set(dates), key=dates.count)

        all_parsed = []
        is_clean_candidate = True
        for ts in raw_tss:
            if not full_ts_regex.match(ts):
                is_clean_candidate = False
                break
            dt = datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S")
            if dt.strftime("%Y-%m-%d") != case_date_str:
                is_clean_candidate = False
                break
            all_parsed.append(dt)

        if not is_clean_candidate:
            continue

        # Check strict monotonicity and plausible step durations (between 2 min and 4 hours)
        is_strictly_valid = True
        durations = []
        for k in range(4):
            dur = (all_parsed[k + 1] - all_parsed[k]).total_seconds()
            if not (120.0 <= dur <= 14400.0):
                is_strictly_valid = False
                break
            durations.append(dur)

        if is_strictly_valid:
            for k in range(4):
                clean_deltas[k].append(durations[k])

    # Compute robust statistics
    median_delta = {}
    lower_bound = {}
    upper_bound = {}

    for k in range(4):
        deltas = clean_deltas[k]
        if len(deltas) >= 5:
            med = float(np.median(deltas))
            q25 = float(np.percentile(deltas, 25))
            q75 = float(np.percentile(deltas, 75))
            iqr = max(q75 - q25, 300.0)
            median_delta[k] = med
            lower_bound[k] = max(120.0, q25 - 2.5 * iqr)
            upper_bound[k] = q75 + 2.5 * iqr
        else:
            median_delta[k] = 3600.0 if k < 3 else 2400.0
            lower_bound[k] = 300.0
            upper_bound[k] = 10800.0

    # Pass 2: Repair each case
    corrected_timestamps = {}
    is_corrected_flags = {}

    for _, group in df_out.groupby("CaseID", sort=False):
        indices = list(group.index)
        n = len(indices)

        raw_tss = [
            str(group.loc[idx, "Timestamp"]).strip()
            if pd.notna(group.loc[idx, "Timestamp"])
            and str(group.loc[idx, "Timestamp"]).strip() not in ("nan", "None", "NaT")
            else ""
            for idx in indices
        ]

        # Determine dominant case date
        dates = [date_regex.search(ts).group(0) for ts in raw_tss if date_regex.search(ts)]
        if dates:
            case_date_str = max(set(dates), key=dates.count)
        else:
            case_date_str = "2026-09-01"
        case_date = datetime.datetime.strptime(case_date_str, "%Y-%m-%d").date()

        # Parse timestamps aligning time components with case_date
        dts = []
        for ts in raw_tss:
            if full_ts_regex.match(ts):
                try:
                    parsed = datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S")
                    dts.append(datetime.datetime.combine(case_date, parsed.time()))
                except Exception:
                    dts.append(None)
            else:
                dts.append(None)

        swapped_indices = set()

        # Check for swapped timestamps
        # A swapped pair occurs when two activities have inverted timestamps
        if n == 5:
            # Check if sequence is already valid
            is_valid_already = all(d is not None for d in dts) and all(
                lower_bound[k] <= (dts[k + 1] - dts[k]).total_seconds() <= upper_bound[k]
                for k in range(4)
            )

            if not is_valid_already:
                best_swap = None
                best_score = float("inf")

                for p in range(5):
                    for q in range(p + 1, 5):
                        if dts[p] is not None and dts[q] is not None and dts[p] > dts[q]:
                            dts_swap = list(dts)
                            dts_swap[p], dts_swap[q] = dts_swap[q], dts_swap[p]

                            # Check if the swap produces valid transitions among available dates
                            valid_swap = True
                            score = 0.0
                            for k in range(4):
                                if dts_swap[k] is not None and dts_swap[k + 1] is not None:
                                    dur = (dts_swap[k + 1] - dts_swap[k]).total_seconds()
                                    if not (lower_bound[k] <= dur <= upper_bound[k]):
                                        valid_swap = False
                                        break
                                    score += abs(dur - median_delta[k])

                            if valid_swap and score < best_score:
                                best_score = score
                                best_swap = (p, q)

                if best_swap is not None:
                    p, q = best_swap
                    dts[p], dts[q] = dts[q], dts[p]
                    swapped_indices.add(p)
                    swapped_indices.add(q)

        # Identify valid subset and impute missing/invalid timestamps
        if n == 5:
            # Find the largest subset of indices that strictly respects bounds
            best_subset = []
            best_sub_score = float("inf")

            for mask in range(1, 32):
                subset = [i for i in range(5) if (mask & (1 << i))]
                if any(dts[i] is None for i in subset):
                    continue

                valid_sub = True
                sub_score = 0.0
                for a in range(len(subset) - 1):
                    i, j = subset[a], subset[a + 1]
                    dur = (dts[j] - dts[i]).total_seconds()
                    exp_min = sum(lower_bound[m] for m in range(i, j))
                    exp_max = sum(upper_bound[m] for m in range(i, j))
                    exp_med = sum(median_delta[m] for m in range(i, j))
                    if not (exp_min <= dur <= exp_max):
                        valid_sub = False
                        break
                    sub_score += abs(dur - exp_med)

                if valid_sub:
                    if len(subset) > len(best_subset) or (
                        len(subset) == len(best_subset) and sub_score < best_sub_score
                    ):
                        best_subset = subset
                        best_sub_score = sub_score

            # Fallback if no pair satisfied strict bounds
            if len(best_subset) < 2:
                for mask in range(1, 32):
                    subset = [i for i in range(5) if (mask & (1 << i))]
                    if any(dts[i] is None for i in subset):
                        continue
                    if all(dts[subset[a]] < dts[subset[a + 1]] for a in range(len(subset) - 1)):
                        if len(subset) > len(best_subset):
                            best_subset = subset

            valid_set = set(best_subset)

            # Impute invalid/missing timestamps using interpolation
            for k in range(5):
                if k not in valid_set:
                    preceding = [i for i in best_subset if i < k]
                    succeeding = [j for j in best_subset if j > k]

                    if preceding and succeeding:
                        i = preceding[-1]
                        j = succeeding[0]
                        exp_ik = sum(median_delta[m] for m in range(i, k))
                        exp_ij = sum(median_delta[m] for m in range(i, j))
                        span = (dts[j] - dts[i]).total_seconds()
                        fraction = exp_ik / exp_ij if exp_ij > 0 else 0.5
                        dts[k] = dts[i] + datetime.timedelta(seconds=round(span * fraction))
                    elif preceding:
                        i = preceding[-1]
                        exp_ik = sum(median_delta[m] for m in range(i, k))
                        dts[k] = dts[i] + datetime.timedelta(seconds=round(exp_ik))
                    elif succeeding:
                        j = succeeding[0]
                        exp_kj = sum(median_delta[m] for m in range(k, j))
                        dts[k] = dts[j] - datetime.timedelta(seconds=round(exp_kj))
                    else:
                        base = datetime.datetime.combine(case_date, datetime.time(9, 0, 0))
                        exp_k = sum(median_delta[m] for m in range(k))
                        dts[k] = base + datetime.timedelta(seconds=round(exp_k))

            # Ensure strict monotonicity across all 5 events
            for k in range(4):
                if dts[k + 1] <= dts[k]:
                    dts[k + 1] = dts[k] + datetime.timedelta(seconds=round(median_delta[k]))

        # Final string formatting and correction tracking
        for pos, idx in enumerate(indices):
            dt_val = dts[pos]
            final_str = dt_val.strftime("%Y-%m-%dT%H:%M:%S")
            raw_str = raw_tss[pos]

            is_corr = (pos in swapped_indices) or (final_str != raw_str)
            corrected_timestamps[idx] = final_str
            is_corrected_flags[idx] = is_corr

    df_out["Timestamp"] = [corrected_timestamps[idx] for idx in df_out.index]
    df_out["is_corrected"] = [is_corrected_flags[idx] for idx in df_out.index]

    return df_out