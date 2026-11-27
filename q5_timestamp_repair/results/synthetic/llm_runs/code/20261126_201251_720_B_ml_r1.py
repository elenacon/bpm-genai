from collections import Counter
from datetime import datetime, timedelta
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder


def repair(df: pd.DataFrame) -> pd.DataFrame:
    def to_dense(arr):
        if hasattr(arr, "toarray"):
            return arr.toarray()
        return np.asarray(arr)

    # 1. Parse raw timestamps without strptime to avoid _strptime module import
    ts_pattern = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})$")

    def parse_iso(val):
        if pd.isna(val) or not isinstance(val, str):
            return None
        m = ts_pattern.match(val.strip())
        if not m:
            return None
        try:
            y, mo, d, h, mi, s = map(int, m.groups())
            return datetime(y, mo, d, h, mi, s)
        except ValueError:
            return None

    def format_iso(dt):
        return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}"

    raw_parsed = [parse_iso(val) for val in df["Timestamp"]]

    # 2. Determine global reference date in case of total ambiguity
    all_valid_dates = [dt.date() for dt in raw_parsed if dt is not None]
    global_default_date = (
        Counter(all_valid_dates).most_common(1)[0][0]
        if all_valid_dates
        else datetime(2026, 9, 1).date()
    )

    # 3. Helper to find Longest Strictly Increasing Subsequence (LIS)
    def find_lis(items):
        if not items:
            return []
        n_items = len(items)
        dp = [1] * n_items
        parent = [-1] * n_items
        for i in range(n_items):
            for j in range(i):
                if items[j][1] < items[i][1]:
                    if dp[j] + 1 > dp[i]:
                        dp[i] = dp[j] + 1
                        parent[i] = j
        max_len = max(dp)
        ends = [i for i in range(n_items) if dp[i] == max_len]
        best_seq = None
        best_score = float("inf")
        for end in ends:
            seq = []
            curr = end
            while curr != -1:
                seq.append(items[curr])
                curr = parent[curr]
            seq.reverse()
            if len(seq) > 1:
                durations = [
                    (seq[k][1] - seq[k - 1][1]).total_seconds()
                    for k in range(1, len(seq))
                ]
                score = sum((d - 3600.0) ** 2 for d in durations)
            else:
                score = 0.0
            if score < best_score:
                best_score = score
                best_seq = seq
        return [item[0] for item in best_seq]

    # 4. Group rows by CaseID and detect valid timestamps per case
    case_indices = df.groupby("CaseID", sort=False).indices
    valid_set = set()
    case_dates = {}

    for case_id, row_idxs in case_indices.items():
        parsed_in_case = [
            (idx, raw_parsed[idx])
            for idx in row_idxs
            if raw_parsed[idx] is not None
        ]
        dates_in_case = [dt.date() for _, dt in parsed_in_case]
        if dates_in_case:
            c_date = Counter(dates_in_case).most_common(1)[0][0]
        else:
            c_date = global_default_date
        case_dates[case_id] = c_date

        candidates = [
            (idx, dt) for idx, dt in parsed_in_case if dt.date() == c_date
        ]
        chosen_indices = find_lis(candidates)
        for idx in chosen_indices:
            valid_set.add(idx)

    # 5. Extract features to train regression model for step durations
    all_cat = []
    train_cat = []
    train_num = []
    train_y = []

    for case_id, row_idxs in case_indices.items():
        for k in range(1, len(row_idxs)):
            p_idx = row_idxs[k - 1]
            c_idx = row_idxs[k]
            cat_feat = [
                str(df.at[c_idx, "Activity"]),
                str(df.at[p_idx, "Activity"]),
                str(df.at[c_idx, "User"]),
                str(df.at[p_idx, "User"]),
            ]
            all_cat.append(cat_feat)
            if p_idx in valid_set and c_idx in valid_set:
                dur = (raw_parsed[c_idx] - raw_parsed[p_idx]).total_seconds()
                if dur > 0:
                    train_cat.append(cat_feat)
                    train_num.append(
                        [
                            k,
                            float(df.at[c_idx, "Cost"]),
                            float(df.at[p_idx, "Cost"]),
                        ]
                    )
                    train_y.append(dur)

    ohe = OneHotEncoder(handle_unknown="ignore")
    ohe.fit(
        all_cat
        if all_cat
        else [["Register Claim", "Register Claim", "User_A", "User_A"]]
    )

    if len(train_y) >= 5:
        X_cat = to_dense(ohe.transform(train_cat))
        X_num = np.array(train_num, dtype=float)
        X_train = np.hstack([X_cat, X_num])
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, np.array(train_y, dtype=float))
    else:
        rf = None

    # 6. Reconstruct each case using valid neighbours & predicted durations
    n_total = len(df)
    final_timestamps = [None] * n_total
    is_corrected = [False] * n_total

    for case_id, row_idxs in case_indices.items():
        n = len(row_idxs)
        c_date = case_dates[case_id]
        case_valid = [idx in valid_set for idx in row_idxs]
        res_ts = [
            raw_parsed[idx] if case_valid[i] else None
            for i, idx in enumerate(row_idxs)
        ]

        # Predict durations for each step
        pred_d = [0.0] * n
        for k in range(1, n):
            p_idx = row_idxs[k - 1]
            c_idx = row_idxs[k]
            if rf is not None:
                c_feat = [
                    [
                        str(df.at[c_idx, "Activity"]),
                        str(df.at[p_idx, "Activity"]),
                        str(df.at[c_idx, "User"]),
                        str(df.at[p_idx, "User"]),
                    ]
                ]
                n_feat = [
                    [
                        k,
                        float(df.at[c_idx, "Cost"]),
                        float(df.at[p_idx, "Cost"]),
                    ]
                ]
                X_step = np.hstack(
                    [to_dense(ohe.transform(c_feat)), np.array(n_feat)]
                )
                pred_val = float(rf.predict(X_step)[0])
                pred_d[k] = max(60.0, pred_val)
            else:
                pred_d[k] = 3600.0

        v_pos = [i for i in range(n) if res_ts[i] is not None]

        if v_pos:
            # Backward fill head
            if v_pos[0] > 0:
                for i in range(v_pos[0] - 1, -1, -1):
                    res_ts[i] = res_ts[i + 1] - timedelta(
                        seconds=round(pred_d[i + 1])
                    )
                if res_ts[0].date() < c_date:
                    start_time = datetime.combine(
                        c_date, datetime.min.time()
                    ) + timedelta(hours=8)
                    if start_time >= res_ts[v_pos[0]]:
                        start_time = datetime.combine(
                            c_date, datetime.min.time()
                        ) + timedelta(minutes=1)
                    T_head = (res_ts[v_pos[0]] - start_time).total_seconds()
                    D_head = sum(pred_d[1 : v_pos[0] + 1]) or 1.0
                    accum = 0.0
                    for i in range(v_pos[0]):
                        res_ts[i] = start_time + timedelta(
                            seconds=round((accum / D_head) * T_head)
                        )
                        accum += pred_d[i + 1]
                        if i > 0 and res_ts[i] <= res_ts[i - 1]:
                            res_ts[i] = res_ts[i - 1] + timedelta(seconds=1)

            # Interpolate interior gaps
            for j in range(len(v_pos) - 1):
                start_i = v_pos[j]
                end_i = v_pos[j + 1]
                if end_i > start_i + 1:
                    T = (res_ts[end_i] - res_ts[start_i]).total_seconds()
                    D = sum(pred_d[start_i + 1 : end_i + 1]) or 1.0
                    accum = 0.0
                    for i in range(start_i + 1, end_i):
                        accum += pred_d[i]
                        sec = round((accum / D) * T)
                        res_ts[i] = res_ts[start_i] + timedelta(seconds=sec)
                        if res_ts[i] <= res_ts[i - 1]:
                            res_ts[i] = res_ts[i - 1] + timedelta(seconds=1)

            # Forward fill tail
            if v_pos[-1] < n - 1:
                for i in range(v_pos[-1] + 1, n):
                    res_ts[i] = res_ts[i - 1] + timedelta(
                        seconds=round(pred_d[i])
                    )
                if res_ts[-1].date() > c_date:
                    end_time = datetime.combine(
                        c_date, datetime.min.time()
                    ) + timedelta(hours=20)
                    if end_time <= res_ts[v_pos[-1]]:
                        end_time = datetime.combine(
                            c_date, datetime.max.time()
                        ) - timedelta(minutes=1)
                    T_tail = (end_time - res_ts[v_pos[-1]]).total_seconds()
                    D_tail = sum(pred_d[v_pos[-1] + 1 : n]) or 1.0
                    accum = 0.0
                    for i in range(v_pos[-1] + 1, n):
                        accum += pred_d[i]
                        res_ts[i] = res_ts[v_pos[-1]] + timedelta(
                            seconds=round((accum / D_tail) * T_tail)
                        )
                        if res_ts[i] <= res_ts[i - 1]:
                            res_ts[i] = res_ts[i - 1] + timedelta(seconds=1)
        else:
            base_time = datetime.combine(
                c_date, datetime.min.time()
            ) + timedelta(hours=9)
            res_ts[0] = base_time
            for i in range(1, n):
                res_ts[i] = res_ts[i - 1] + timedelta(seconds=round(pred_d[i]))

        for i, idx in enumerate(row_idxs):
            if case_valid[i]:
                final_timestamps[idx] = str(df.at[idx, "Timestamp"]).strip()
                is_corrected[idx] = False
            else:
                final_timestamps[idx] = format_iso(res_ts[i])
                is_corrected[idx] = True

    out_df = df.copy()
    out_df["Timestamp"] = final_timestamps
    out_df["is_corrected"] = is_corrected
    return out_df