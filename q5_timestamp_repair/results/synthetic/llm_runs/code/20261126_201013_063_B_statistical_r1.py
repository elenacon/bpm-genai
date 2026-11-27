from datetime import datetime, timedelta
import math
import re
import numpy as np
import pandas as pd


def repair(df: pd.DataFrame) -> pd.DataFrame:
    full_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})$")
    date_pattern = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
    trunc_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2})")

    def parse_full(ts_str):
        if not isinstance(ts_str, str):
            return None
        m = full_pattern.match(ts_str.strip())
        if not m:
            return None
        y, mth, d = map(int, m.group(1).split("-"))
        h, mn, s = map(int, m.group(2).split(":"))
        return datetime(y, mth, d, h, mn, s)

    def to_iso(dt):
        return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}"

    # Step 1: Determine the single calendar day for each case
    case_dates = {}
    for case_id, group in df.groupby("CaseID", sort=False):
        date_counts = {}
        for ts in group["Timestamp"]:
            if isinstance(ts, str):
                m = date_pattern.search(ts)
                if m:
                    d = m.group(1)
                    date_counts[d] = date_counts.get(d, 0) + 1
        if date_counts:
            case_dates[case_id] = max(date_counts, key=date_counts.get)
        else:
            case_dates[case_id] = "2026-09-01"

    # Helper: Longest strictly increasing subsequence
    def find_lis(items):
        if not items:
            return []
        n = len(items)
        dp = [[items[i][0]] for i in range(n)]
        for i in range(n):
            for j in range(i):
                if items[j][1] < items[i][1]:
                    if len(dp[j]) + 1 > len(dp[i]):
                        dp[i] = dp[j] + [items[i][0]]
        return max(dp, key=len)

    # Step 2: Identify clean valid events to learn robust transition durations
    clean_indices_all = set()
    dt_map = {}
    for case_id, group in df.groupby("CaseID", sort=False):
        c_date = case_dates[case_id]
        c_y, c_m, c_d = map(int, c_date.split("-"))
        valid_items = []
        for idx, ts in zip(group.index, group["Timestamp"]):
            if isinstance(ts, str):
                m = full_pattern.match(ts.strip())
                if m and m.group(1) == c_date:
                    h, mn, s = map(int, m.group(2).split(":"))
                    dt_val = datetime(c_y, c_m, c_d, h, mn, s)
                    valid_items.append((idx, dt_val))
                    dt_map[idx] = dt_val
        clean_indices = set(find_lis(valid_items))
        clean_indices_all.update(clean_indices)

    # Step 3: Compute median durations for consecutive activities from clean events
    durations_by_transition = {}
    all_durations = []
    for case_id, group in df.groupby("CaseID", sort=False):
        indices = group.index.tolist()
        for i in range(len(indices) - 1):
            idx1, idx2 = indices[i], indices[i + 1]
            if idx1 in clean_indices_all and idx2 in clean_indices_all:
                t1 = dt_map[idx1]
                t2 = dt_map[idx2]
                dur = (t2 - t1).total_seconds()
                if dur > 0:
                    trans = (
                        df.loc[idx1, "Activity"].strip(),
                        df.loc[idx2, "Activity"].strip(),
                    )
                    durations_by_transition.setdefault(trans, []).append(dur)
                    all_durations.append(dur)

    median_durations = {
        trans: float(np.median(durs))
        for trans, durs in durations_by_transition.items()
    }
    overall_median = (
        float(np.median(all_durations)) if all_durations else 3600.0
    )

    # Helper: Ensure sequence of timestamps is strictly increasing within bounds
    def make_valid_sequence(raw_times, lower_bound, upper_bound):
        rounded = []
        for t in raw_times:
            r = t.replace(second=0, microsecond=0)
            if t.second >= 30:
                r += timedelta(minutes=1)
            rounded.append(r)
        valid = True
        curr = lower_bound
        for r in rounded:
            if r <= curr:
                valid = False
                break
            curr = r
        if valid and curr < upper_bound:
            return rounded

        res = []
        curr = lower_bound
        n = len(raw_times)
        for i, t in enumerate(raw_times):
            max_allowed = upper_bound - timedelta(seconds=(n - 1 - i))
            min_allowed = curr + timedelta(seconds=1)
            t_sec = t.replace(microsecond=0)
            t_val = min(max(t_sec, min_allowed), max_allowed)
            res.append(t_val)
            curr = t_val
        return res

    # Step 4: Repair timestamps per case
    repaired_timestamps = {}
    for case_id, group in df.groupby("CaseID", sort=False):
        c_date = case_dates[case_id]
        c_y, c_m, c_d = map(int, c_date.split("-"))
        indices = group.index.tolist()
        n = len(indices)

        valid_items = []
        wrong_date_items = []
        trunc_hours = {}

        for idx in indices:
            ts = group.loc[idx, "Timestamp"]
            if isinstance(ts, str):
                ts_clean = ts.strip()
                m_full = full_pattern.match(ts_clean)
                if m_full:
                    h, mn, s = map(int, m_full.group(2).split(":"))
                    dt_val = datetime(c_y, c_m, c_d, h, mn, s)
                    if m_full.group(1) == c_date:
                        valid_items.append((idx, dt_val))
                    else:
                        wrong_date_items.append((idx, dt_val))
                    continue
                m_trunc = trunc_pattern.match(ts_clean)
                if m_trunc:
                    trunc_hours[idx] = int(m_trunc.group(2))

        # Anchors from correct timestamps
        lis_indices = set(find_lis(valid_items))
        known_times = {idx: dt for idx, dt in valid_items if idx in lis_indices}

        # Check if wrong-date items have valid times that fit monotonically
        for idx, dt in wrong_date_items:
            prev_times = [
                known_times[i] for i in indices if i < idx and i in known_times
            ]
            next_times = [
                known_times[i] for i in indices if i > idx and i in known_times
            ]
            t_prev = max(prev_times) if prev_times else None
            t_next = min(next_times) if next_times else None

            if (t_prev is None or dt > t_prev) and (
                t_next is None or dt < t_next
            ):
                known_times[idx] = dt

        # Impute missing, truncated, or non-monotonic timestamps
        missing_indices = [idx for idx in indices if idx not in known_times]
        if missing_indices:
            blocks = []
            curr_block = [missing_indices[0]]
            for k in range(1, len(missing_indices)):
                prev_pos = indices.index(missing_indices[k - 1])
                curr_pos = indices.index(missing_indices[k])
                if curr_pos == prev_pos + 1:
                    curr_block.append(missing_indices[k])
                else:
                    blocks.append(curr_block)
                    curr_block = [missing_indices[k]]
            blocks.append(curr_block)

            for block in blocks:
                first_pos = indices.index(block[0])
                last_pos = indices.index(block[-1])
                t_prev = (
                    known_times.get(indices[first_pos - 1])
                    if first_pos > 0
                    else None
                )
                t_next = (
                    known_times.get(indices[last_pos + 1])
                    if last_pos < n - 1
                    else None
                )

                if t_prev is not None and t_next is not None:
                    total_sec = (t_next - t_prev).total_seconds()
                    step_durs = []
                    for k in range(len(block) + 1):
                        act_a = group.loc[
                            indices[first_pos - 1 + k], "Activity"
                        ].strip()
                        act_b = group.loc[
                            indices[first_pos + k], "Activity"
                        ].strip()
                        d = median_durations.get(
                            (act_a, act_b), overall_median
                        )
                        step_durs.append(d if d > 0 else overall_median)
                    sum_d = sum(step_durs)

                    cum = 0.0
                    raw_times = []
                    for k, b_idx in enumerate(block):
                        cum += step_durs[k]
                        frac = cum / sum_d
                        target = t_prev + timedelta(seconds=frac * total_sec)
                        if b_idx in trunc_hours:
                            h = trunc_hours[b_idx]
                            t_min = max(
                                t_prev + timedelta(seconds=1),
                                datetime(c_y, c_m, c_d, h, 0, 0),
                            )
                            t_max = min(
                                t_next - timedelta(seconds=1),
                                datetime(c_y, c_m, c_d, h, 59, 59),
                            )
                            if t_min <= t_max:
                                target = min(max(target, t_min), t_max)
                        raw_times.append(target)

                    final_times = make_valid_sequence(raw_times, t_prev, t_next)
                    for b_idx, f_t in zip(block, final_times):
                        known_times[b_idx] = f_t

                elif t_prev is not None:
                    curr = t_prev
                    for b_idx in block:
                        b_pos = indices.index(b_idx)
                        act_a = group.loc[
                            indices[b_pos - 1], "Activity"
                        ].strip()
                        act_b = group.loc[b_idx, "Activity"].strip()
                        dur = median_durations.get(
                            (act_a, act_b), overall_median
                        )
                        dur = dur if dur > 0 else overall_median
                        target = curr + timedelta(seconds=dur)
                        t_min = target.replace(second=0, microsecond=0)
                        if target.second >= 30:
                            t_min += timedelta(minutes=1)
                        if t_min <= curr:
                            t_min = curr + timedelta(minutes=1)
                        day_end = datetime(c_y, c_m, c_d, 23, 59, 0)
                        if t_min > day_end:
                            t_min = day_end
                        known_times[b_idx] = t_min
                        curr = t_min

                elif t_next is not None:
                    curr = t_next
                    times_rev = []
                    for b_idx in reversed(block):
                        b_pos = indices.index(b_idx)
                        act_a = group.loc[b_idx, "Activity"].strip()
                        act_b = group.loc[
                            indices[b_pos + 1], "Activity"
                        ].strip()
                        dur = median_durations.get(
                            (act_a, act_b), overall_median
                        )
                        dur = dur if dur > 0 else overall_median
                        target = curr - timedelta(seconds=dur)
                        t_min = target.replace(second=0, microsecond=0)
                        if target.second >= 30:
                            t_min += timedelta(minutes=1)
                        if t_min >= curr:
                            t_min = curr - timedelta(minutes=1)
                        day_start = datetime(c_y, c_m, c_d, 0, 0, 0)
                        if t_min < day_start:
                            t_min = day_start
                        times_rev.append(t_min)
                        curr = t_min
                    for b_idx, f_t in zip(reversed(block), times_rev):
                        known_times[b_idx] = f_t
                else:
                    curr = datetime(c_y, c_m, c_d, 9, 0, 0)
                    for b_idx in block:
                        known_times[b_idx] = curr
                        curr += timedelta(minutes=30)

        for idx in indices:
            repaired_timestamps[idx] = to_iso(known_times[idx])

    # Step 5: Format output dataframe and populate is_corrected column
    out_df = df.copy()
    out_df["Timestamp"] = [repaired_timestamps[i] for i in df.index]
    out_df["is_corrected"] = [
        pd.isna(orig) or str(orig).strip() != corr
        for orig, corr in zip(df["Timestamp"], out_df["Timestamp"])
    ]
    return out_df