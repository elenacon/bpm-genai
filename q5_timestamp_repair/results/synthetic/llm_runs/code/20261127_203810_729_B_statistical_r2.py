from datetime import date, datetime, time, timedelta
import math
import re
import numpy as np
import pandas as pd


def repair(df: pd.DataFrame) -> pd.DataFrame:
    valid_ts_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")

    # Detect if valid timestamps across the dataset are all minute-aligned (:00)
    all_zeros = True
    for ts in df["Timestamp"]:
        if isinstance(ts, str) and valid_ts_pattern.match(ts):
            if not ts.endswith(":00"):
                all_zeros = False
                break

    def round_dt(dt: datetime, minute_align: bool) -> datetime:
        secs = dt.second + dt.microsecond / 1e6
        if minute_align:
            dt_base = dt.replace(second=0, microsecond=0)
            if secs >= 30:
                dt_base += timedelta(minutes=1)
            return dt_base
        else:
            dt_base = dt.replace(microsecond=0)
            if dt.microsecond >= 500000:
                dt_base += timedelta(seconds=1)
            return dt_base

    # Group row indices by CaseID, preserving input order
    case_indices = {}
    for idx, case_id in enumerate(df["CaseID"]):
        case_indices.setdefault(case_id, []).append(idx)

    # Compute step durations from clean cases
    durations = {0: [], 1: [], 2: [], 3: []}
    for case_id, idxs in case_indices.items():
        if len(idxs) != 5:
            continue
        case_ts = [df["Timestamp"].iloc[i] for i in idxs]
        if not all(
            isinstance(s, str) and valid_ts_pattern.match(s) for s in case_ts
        ):
            continue
        dates = [s[:10] for s in case_ts]
        if len(set(dates)) != 1:
            continue
        dts = [datetime.strptime(s, "%Y-%m-%dT%H:%M:%S") for s in case_ts]
        diffs = [(dts[k + 1] - dts[k]).total_seconds() for k in range(4)]
        if all(0 < diff < 28800 for diff in diffs) and (
            dts[4] - dts[0]
        ).total_seconds() < 43200:
            for k in range(4):
                durations[k].append(diffs[k])

    med_delta = []
    for k in range(4):
        if len(durations[k]) > 0:
            med = float(np.median(durations[k]))
        else:
            med = 3600.0
        med_delta.append(med)

    new_timestamps = {}

    for case_id, idxs in case_indices.items():
        case_ts_raw = [df["Timestamp"].iloc[i] for i in idxs]
        n = len(idxs)

        # 1. Determine dominant calendar date of the case
        dates = []
        for s in case_ts_raw:
            if isinstance(s, str):
                m = re.match(r"(\d{4}-\d{2}-\d{2})", s)
                if m:
                    dates.append(m.group(1))
        if dates:
            case_date_str = max(set(dates), key=dates.count)
        else:
            case_date_str = "2026-09-01"
        case_d = datetime.strptime(case_date_str, "%Y-%m-%d").date()

        # 2. Parse timestamps and normalize dates to the case date
        parsed = []
        for s in case_ts_raw:
            if isinstance(s, str) and valid_ts_pattern.match(s):
                dt = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")
                dt = dt.replace(
                    year=case_d.year, month=case_d.month, day=case_d.day
                )
                parsed.append(dt)
            else:
                parsed.append(None)

        # 3. Detect and fix swapped pair
        has_inversion = False
        for i in range(n):
            for j in range(i + 1, n):
                if (
                    parsed[i] is not None
                    and parsed[j] is not None
                    and parsed[i] >= parsed[j]
                ):
                    has_inversion = True
                    break
            if has_inversion:
                break

        if has_inversion:
            best_swap = None
            best_score = float("inf")
            for i in range(n):
                for j in range(i + 1, n):
                    if (
                        parsed[i] is not None
                        and parsed[j] is not None
                        and parsed[i] > parsed[j]
                    ):
                        cand = list(parsed)
                        cand[i], cand[j] = cand[j], cand[i]
                        valid_idx = [k for k in range(n) if cand[k] is not None]
                        cand_increasing = all(
                            cand[valid_idx[k]] < cand[valid_idx[k + 1]]
                            for k in range(len(valid_idx) - 1)
                        )
                        if cand_increasing:
                            gaps_ok = True
                            score = 0.0
                            for k in range(len(valid_idx) - 1):
                                u, v = valid_idx[k], valid_idx[k + 1]
                                gap = (cand[v] - cand[u]).total_seconds()
                                exp_gap = sum(
                                    med_delta[p]
                                    for p in range(
                                        u, min(v, len(med_delta) - 1)
                                    )
                                )
                                if gap < 60 or gap > 3.5 * exp_gap + 3600:
                                    gaps_ok = False
                                    break
                                score += (
                                    abs(gap - exp_gap) / exp_gap
                                    if exp_gap > 0
                                    else gap
                                )
                            if gaps_ok and score < best_score:
                                best_score = score
                                best_swap = (i, j)
            if best_swap is not None:
                i, j = best_swap
                parsed[i], parsed[j] = parsed[j], parsed[i]

        # 4. Check validity of parsed timestamps and filter out outliers
        valid_present = [k for k in range(n) if parsed[k] is not None]
        is_all_valid = (len(valid_present) == n) and all(
            parsed[k] < parsed[k + 1] for k in range(n - 1)
        )
        if is_all_valid:
            for k in range(n - 1):
                gap = (parsed[k + 1] - parsed[k]).total_seconds()
                exp_gap = med_delta[k] if k < len(med_delta) else 3600.0
                if gap < 60 or gap > 3.5 * exp_gap + 3600:
                    is_all_valid = False
                    break

        if not is_all_valid:
            # Find the largest subset of valid timestamps with consistent durations
            subsets = [[]]
            for x in valid_present:
                subsets += [sub + [x] for sub in subsets]

            best_subset = []
            best_sub_score = float("inf")
            for sub in subsets:
                if not sub:
                    continue
                ok = True
                score = 0.0
                for k in range(len(sub) - 1):
                    u, v = sub[k], sub[k + 1]
                    gap = (parsed[v] - parsed[u]).total_seconds()
                    exp_gap = sum(
                        med_delta[p]
                        for p in range(u, min(v, len(med_delta) - 1))
                    )
                    if gap < 60 or gap > 3.5 * exp_gap + 3600:
                        ok = False
                        break
                    score += abs(gap - exp_gap)
                if ok:
                    cand_key = (-len(sub), score)
                    best_key = (-len(best_subset), best_sub_score)
                    if cand_key < best_key:
                        best_subset = sub
                        best_sub_score = score

            for k in range(n):
                if k not in best_subset:
                    parsed[k] = None

        # 5. Impute missing/invalid timestamps by interpolation & extrapolation
        valid_indices = [k for k in range(n) if parsed[k] is not None]
        if len(valid_indices) == 0:
            base_dt = datetime.combine(case_d, time(9, 0, 0))
            parsed[0] = base_dt
            for k in range(n - 1):
                m_delta = med_delta[k] if k < len(med_delta) else 3600.0
                parsed[k + 1] = parsed[k] + timedelta(seconds=m_delta)
            valid_indices = list(range(n))

        # Interior interpolation
        for i in range(len(valid_indices) - 1):
            u = valid_indices[i]
            v = valid_indices[i + 1]
            if v > u + 1:
                tot_exp = sum(
                    med_delta[p]
                    for p in range(u, min(v, len(med_delta) - 1))
                )
                act_dur = (parsed[v] - parsed[u]).total_seconds()
                for m in range(u + 1, v):
                    m_exp = sum(
                        med_delta[p]
                        for p in range(u, min(m, len(med_delta) - 1))
                    )
                    ratio = (
                        m_exp / tot_exp if tot_exp > 0 else (m - u) / (v - u)
                    )
                    interp_dt = parsed[u] + timedelta(seconds=act_dur * ratio)
                    parsed[m] = round_dt(interp_dt, all_zeros)

        # Extrapolate backwards
        min_v = min(valid_indices)
        for m in range(min_v - 1, -1, -1):
            m_delta = med_delta[m] if m < len(med_delta) else 3600.0
            extrap_dt = parsed[m + 1] - timedelta(seconds=m_delta)
            parsed[m] = round_dt(extrap_dt, all_zeros)

        # Extrapolate forwards
        max_v = max(valid_indices)
        for m in range(max_v + 1, n):
            m_delta = med_delta[m - 1] if m - 1 < len(med_delta) else 3600.0
            extrap_dt = parsed[m - 1] + timedelta(seconds=m_delta)
            parsed[m] = round_dt(extrap_dt, all_zeros)

        # Ensure strictly increasing order
        for k in range(n - 1):
            if parsed[k + 1] <= parsed[k]:
                step = 60 if all_zeros else 1
                parsed[k + 1] = parsed[k] + timedelta(seconds=step)

        # Ensure all events remain on the case calendar day
        for k in range(n):
            if parsed[k].date() != case_d:
                parsed[k] = parsed[k].replace(
                    year=case_d.year, month=case_d.month, day=case_d.day
                )
                parsed[k] = round_dt(parsed[k], all_zeros)

        for k in range(n - 1):
            if parsed[k + 1] <= parsed[k]:
                step = 60 if all_zeros else 1
                parsed[k + 1] = parsed[k] + timedelta(seconds=step)

        for k, idx in enumerate(idxs):
            new_timestamps[idx] = parsed[k].strftime("%Y-%m-%dT%H:%M:%S")

    out_df = df.copy()
    corrected_ts = [new_timestamps[i] for i in range(len(df))]
    orig_ts = [str(x) if pd.notna(x) else "" for x in df["Timestamp"]]

    out_df["Timestamp"] = corrected_ts
    out_df["is_corrected"] = [c != o for c, o in zip(corrected_ts, orig_ts)]
    return out_df