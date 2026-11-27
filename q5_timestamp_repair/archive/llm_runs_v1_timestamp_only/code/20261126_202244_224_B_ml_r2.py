from datetime import datetime, timedelta
import math
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def repair(df: pd.DataFrame) -> pd.DataFrame:
    def parse_ts(val):
        if val is None or pd.isna(val):
            return None
        if not isinstance(val, str):
            val = str(val)
        val = val.strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$", val):
            return None
        try:
            return datetime.strptime(val, "%Y-%m-%dT%H:%M:%S")
        except Exception:
            return None

    def get_mode(items, default=None):
        if not items:
            return default
        counts = {}
        for item in items:
            counts[item] = counts.get(item, 0) + 1
        return max(counts, key=counts.get)

    parsed_all = {idx: parse_ts(val) for idx, val in df["Timestamp"].items()}

    all_valid_dates = [
        dt.date() for dt in parsed_all.values() if dt is not None
    ]
    overall_mode_date = get_mode(
        all_valid_dates, default=datetime(2026, 9, 1).date()
    )

    case_dates = {}
    for case_id, group in df.groupby("CaseID", sort=False):
        group_dates = [
            parsed_all[idx].date()
            for idx in group.index
            if parsed_all[idx] is not None
        ]
        case_dates[case_id] = get_mode(group_dates, default=overall_mode_date)

    lis_indices_all = set()
    for case_id, group in df.groupby("CaseID", sort=False):
        c_date = case_dates[case_id]
        candidates = []
        for pos, idx in enumerate(group.index):
            dt = parsed_all[idx]
            if dt is not None and dt.date() == c_date:
                candidates.append((pos, idx, dt))

        if candidates:
            n_c = len(candidates)
            dp = [1] * n_c
            parent = [-1] * n_c
            for i in range(n_c):
                for j in range(i):
                    if candidates[j][2] < candidates[i][2]:
                        if dp[j] + 1 > dp[i]:
                            dp[i] = dp[j] + 1
                            parent[i] = j
            best_idx = max(range(n_c), key=lambda i: dp[i])
            curr = best_idx
            while curr != -1:
                lis_indices_all.add(candidates[curr][1])
                curr = parent[curr]

    all_pairs = []
    for case_id, group in df.groupby("CaseID", sort=False):
        group_indices = group.index.tolist()
        for pos in range(1, len(group_indices)):
            prev_idx = group_indices[pos - 1]
            curr_idx = group_indices[pos]
            clean = (prev_idx in lis_indices_all) and (
                curr_idx in lis_indices_all
            )
            dur = None
            if clean:
                dur = (
                    parsed_all[curr_idx] - parsed_all[prev_idx]
                ).total_seconds()
            all_pairs.append(
                {
                    "case_id": case_id,
                    "pos": pos,
                    "prev_idx": prev_idx,
                    "curr_idx": curr_idx,
                    "act_prev": str(df.loc[prev_idx, "Activity"]),
                    "act_curr": str(df.loc[curr_idx, "Activity"]),
                    "user_prev": str(df.loc[prev_idx, "User"]),
                    "user_curr": str(df.loc[curr_idx, "User"]),
                    "cost_prev": float(df.loc[prev_idx, "Cost"]),
                    "cost_curr": float(df.loc[curr_idx, "Cost"]),
                    "is_clean": clean,
                    "duration": dur,
                }
            )

    pred_dict = {}
    if all_pairs:
        pairs_df = pd.DataFrame(all_pairs)
        cat_cols = ["act_prev", "act_curr", "user_prev", "user_curr"]
        X_cats = pd.get_dummies(pairs_df[cat_cols], drop_first=False)
        X = pd.concat(
            [
                X_cats,
                pairs_df[["cost_prev", "cost_curr", "pos"]].astype(float),
            ],
            axis=1,
        )

        train_mask = pairs_df["is_clean"] & (pairs_df["duration"] > 0)
        if train_mask.sum() >= 5:
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X[train_mask], pairs_df.loc[train_mask, "duration"])
            preds = rf.predict(X)
        else:
            mean_dur = (
                pairs_df.loc[train_mask, "duration"].mean()
                if train_mask.sum() > 0
                else 3600.0
            )
            preds = np.full(len(pairs_df), mean_dur)

        preds = np.maximum(preds, 60.0)
        pairs_df["pred_duration"] = preds
        pred_dict = {
            (row["case_id"], row["pos"]): row["pred_duration"]
            for _, row in pairs_df.iterrows()
        }

    final_timestamps = {}
    for case_id, group in df.groupby("CaseID", sort=False):
        group_indices = group.index.tolist()
        K = len(group_indices)
        if K == 0:
            continue

        c_date = case_dates[case_id]
        is_valid_list = [idx in lis_indices_all for idx in group_indices]
        ts_list = [
            parsed_all[idx] if is_valid_list[k] else None
            for k, idx in enumerate(group_indices)
        ]
        d = [0.0] + [pred_dict.get((case_id, k), 3600.0) for k in range(1, K)]

        val_pos = [k for k in range(K) if is_valid_list[k]]

        if not val_pos:
            ts_list[0] = datetime(c_date.year, c_date.month, c_date.day, 9, 0, 0)
            for k in range(1, K):
                ts_list[k] = ts_list[k - 1] + timedelta(seconds=float(d[k]))
        else:
            first_v = val_pos[0]
            if first_v > 0:
                sum_d = sum(float(d[j]) for j in range(1, first_v + 1))
                case_start = datetime(
                    c_date.year, c_date.month, c_date.day, 0, 0, 0
                )
                avail = (ts_list[first_v] - case_start).total_seconds()
                scale = (avail * 0.8) / sum_d if sum_d >= avail else 1.0
                for k in range(first_v - 1, -1, -1):
                    ts_list[k] = ts_list[k + 1] - timedelta(
                        seconds=float(d[k + 1]) * scale
                    )

            for a in range(len(val_pos) - 1):
                va = val_pos[a]
                vb = val_pos[a + 1]
                if vb - va > 1:
                    T_actual = (ts_list[vb] - ts_list[va]).total_seconds()
                    D_pred = sum(float(d[j]) for j in range(va + 1, vb + 1))
                    if D_pred <= 0:
                        D_pred = 1.0
                    cum = 0.0
                    for k in range(va + 1, vb):
                        cum += float(d[k])
                        frac = cum / D_pred
                        ts_list[k] = ts_list[va] + timedelta(
                            seconds=T_actual * frac
                        )

            last_v = val_pos[-1]
            if last_v < K - 1:
                sum_d = sum(float(d[j]) for j in range(last_v + 1, K))
                case_end = datetime(
                    c_date.year, c_date.month, c_date.day, 23, 59, 59
                )
                avail = (case_end - ts_list[last_v]).total_seconds()
                scale = (avail * 0.8) / sum_d if sum_d >= avail else 1.0
                for k in range(last_v + 1, K):
                    ts_list[k] = ts_list[k - 1] + timedelta(
                        seconds=float(d[k]) * scale
                    )

        for k in range(K):
            if not is_valid_list[k]:
                dt = ts_list[k]
                if dt.microsecond >= 500000:
                    dt = dt + timedelta(seconds=1)
                ts_list[k] = dt.replace(microsecond=0)

        for k in range(1, K):
            if not is_valid_list[k]:
                if ts_list[k] <= ts_list[k - 1]:
                    ts_list[k] = ts_list[k - 1] + timedelta(seconds=1)

        for k in range(K - 2, -1, -1):
            if not is_valid_list[k]:
                if ts_list[k] >= ts_list[k + 1]:
                    ts_list[k] = ts_list[k + 1] - timedelta(seconds=1)

        for k in range(K):
            orig_idx = group_indices[k]
            if not is_valid_list[k]:
                final_timestamps[orig_idx] = ts_list[k].strftime(
                    "%Y-%m-%dT%H:%M:%S"
                )
            else:
                final_timestamps[orig_idx] = df.loc[orig_idx, "Timestamp"]

    df_out = df.copy()
    df_out["Timestamp"] = [final_timestamps[idx] for idx in df.index]
    df_out["is_corrected"] = df_out["Timestamp"] != df["Timestamp"]
    return df_out