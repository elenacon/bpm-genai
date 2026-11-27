"""
ΕΡΩΤΗΜΑ 5 (χωρίς LLM) — Οι δύο τρόποι διόρθωσης, υλοποιημένοι από εμάς.

    Λύση Α — Στατιστική ("statistical"): διάμεσος διάρκειας κάθε βήματος + παρεμβολή
    Λύση Β — Machine Learning ("ml"):    Random Forest που προβλέπει τη διάρκεια + η ίδια παρεμβολή

Χρησιμεύουν ως ΣΗΜΕΙΟ ΑΝΑΦΟΡΑΣ: δείχνουν τι πρέπει να πετύχουν τα LLMs (σελίδα Ερ. 5)
και μπαίνουν ως επιπλέον γραμμή στους πίνακες των Ερωτημάτων 6 και 7.

Ποια events είναι λάθος το παίρνουμε από το Ερώτημα 1 (q1_errors/results/<log>/errors.csv),
άρα πρώτα τρέχει το:  python q1_errors/find_errors.py

Εκτέλεση (από τον κεντρικό φάκελο):
    python q5_timestamp_repair/repair_without_llm.py

Γράφει στο q5_timestamp_repair/results/<log>/:
    repaired_statistical.csv   ολόκληρο το log διορθωμένο με τη Λύση Α
    repaired_ml.csv            ολόκληρο το log διορθωμένο με τη Λύση Β
    corrections.csv            μόνο τα λανθασμένα events: αρχική τιμή, Λύση Α, Λύση Β (και η σωστή, στο συνθετικό)
    times.csv                  χρόνος εκτέλεσης κάθε λύσης (για το Ερ. 7)

Το repaired_statistical.csv του αρχικού log το χρησιμοποιούν τα Ερωτήματα 2, 3 και 4.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
# Φορτώνεται εδώ, ΠΡΙΝ από τη χρονομέτρηση: η πρώτη φόρτωση της scikit-learn κρατά ~5 s, δεν είναι μέρος
# της Λύσης Β, και αλλιώς θα μετρούσε μόνο στο log που τρέχει πρώτο (times.csv, Ερ. 7)
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
LOGS = {"original": ROOT / "data" / "insurance_claims_log.csv",
        "synthetic": ROOT / "data" / "synthetic_log.csv"}
FULL_FORMAT = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$"


# ----------------------------------------------------------------------------
# 1. Φόρτωση log + ετικέτες λαθών του Ερωτήματος 1
# ----------------------------------------------------------------------------
def load_log(path):
    """Διαβάζει το CSV ως κείμενο (όπως στο Ερ. 1)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["Timestamp"] = df["Timestamp"].str.strip()
    df["Cost"] = df["Cost"].astype(int)
    df["row"] = df.index + 2
    df["case_num"] = df["CaseID"].str.replace("Case_", "").astype(int)
    # step = θέση του event μέσα στο case με τη σειρά των γραμμών του αρχείου (όχι από το όνομα του Activity).
    # Τα ανεστραμμένα βήματα (E5) δεν μπαίνουν στην εκπαίδευση, άρα η θέση τους εδώ δεν επηρεάζει τίποτα.
    df["step"] = df.groupby("CaseID").cumcount()
    full = df["Timestamp"].str.match(FULL_FORMAT)
    df["time"] = pd.to_datetime(df["Timestamp"].where(full), format="%Y-%m-%dT%H:%M:%S")
    df["time_naive"] = pd.to_datetime(df["Timestamp"].replace("", None), format="mixed", errors="coerce")
    return df


def standard_order(df):
    """Η κανονική σειρά των βημάτων = το συχνότερο variant του αρχείου (όπως στο Ερ. 1)."""
    return list(df.groupby("CaseID", sort=False)["Activity"].apply(tuple).value_counts().index[0])


def add_q1_labels(df, log_name):
    """Προσθέτει τη στήλη error_type από το q1_errors/results/<log>/errors.csv ('' = σωστό event)."""
    path = ROOT / "q1_errors" / "results" / log_name / "errors.csv"
    if not path.exists():
        raise FileNotFoundError(f"Δεν βρέθηκε το {path}. Τρέξτε πρώτα: python q1_errors/find_errors.py")
    labels = pd.read_csv(path, encoding="utf-8-sig").set_index("row")["error_type"]
    df = df.copy()
    df["error_type"] = df["row"].map(labels).fillna("")
    return df


# ----------------------------------------------------------------------------
# 2. Αναμενόμενη διάρκεια κάθε βήματος: Λύση Α (διάμεσος) ή Λύση Β (Random Forest)
# ----------------------------------------------------------------------------
def clean_gaps(d):
    """Διάρκειες (λεπτά) μεταξύ ΔΙΑΔΟΧΙΚΩΝ βημάτων, όπου και τα δύο events είναι σωστά.
    Μόνο από αυτές "μαθαίνουν" και οι δύο λύσεις."""
    s = d.sort_values(["case_num", "step"])
    both_ok = (s["error_type"] == "") & (s.groupby("CaseID")["error_type"].shift(1) == "")
    next_step = s.groupby("CaseID")["step"].diff() == 1
    gap = s.groupby("CaseID")["time"].diff().dt.total_seconds() / 60
    return gap[both_ok & next_step].dropna()


def median_gaps(d, gaps):
    """Λύση Α: η διάμεσος ανά δραστηριότητα (δεν επηρεάζεται από ακραίες τιμές)."""
    median_per_activity = gaps.groupby(d.loc[gaps.index, "Activity"]).median()
    return d["Activity"].map(median_per_activity).astype(float), None


def forest_gaps(d, gaps):
    """Λύση Β: Random Forest που προβλέπει τη διάρκεια από δραστηριότητα, χρήστη, κόστος κ.λπ."""
    s = d.sort_values(["case_num", "step"])
    f = pd.DataFrame(index=s.index)
    f["activity"] = s["Activity"]
    f["user"] = s["User"]
    f["cost"] = s["Cost"]
    f["prev_user"] = s.groupby("CaseID")["User"].shift(1).fillna("none")
    f["prev_cost"] = s.groupby("CaseID")["Cost"].shift(1).fillna(0)
    f["step"] = s["step"]
    X = pd.get_dummies(f.loc[d.index], columns=["activity", "user", "prev_user"], dtype=float)

    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42)
    model.fit(X.loc[gaps.index], gaps.values)               # εκπαίδευση ΜΟΝΟ στα σωστά events
    expected = pd.Series(model.predict(X), index=d.index)
    expected[d["step"] == 0] = np.nan                       # το 1ο event του case δεν έχει προηγούμενο
    importance = {c: round(float(v), 3) for c, v in zip(X.columns, model.feature_importances_)}
    return expected, importance


# ----------------------------------------------------------------------------
# 3. Η διόρθωση
# ----------------------------------------------------------------------------
def repair(d, method="statistical"):
    """d = log με στήλη error_type. method = 'statistical' (Λύση Α) ή 'ml' (Λύση Β)."""
    d = d.copy()
    d["fixed"] = d["time"].where(d["error_type"] == "")       # σωστά -> κρατιούνται, λάθη -> NaT

    # Βήμα 0 — E5 (ανεστραμμένα timestamps): οι ίδιοι χρόνοι ξαναμοιράζονται στα βήματα με την κανονική σειρά.
    #          Για δύο βήματα είναι απλή ανταλλαγή (π.χ. Approve <-> Evaluate). Ίδιο και στις δύο λύσεις:
    #          δεν χρειάζεται εκτίμηση διάρκειας, γιατί οι σωστοί χρόνοι υπάρχουν ήδη στο case.
    #          Μετά από αυτό τα events E5 μετρούν ως σωστοί γείτονες για τα υπόλοιπα λάθη.
    rank = {a: k for k, a in enumerate(standard_order(d))}
    for case, rows in d[d["error_type"] == "E5_activity_order"].groupby("CaseID"):
        in_order = sorted(rows.index, key=lambda i: rank.get(d.at[i, "Activity"], len(rank)))
        for i, t in zip(in_order, sorted(rows["time"])):
            d.at[i, "fixed"] = t

    # Βήμα 1 — Αναμενόμενη διάρκεια κάθε βήματος (η μόνη διαφορά των δύο λύσεων)
    gaps = clean_gaps(d)
    expected, importance = (median_gaps if method == "statistical" else forest_gaps)(d, gaps)

    # Βήμα 2 — Κάθε λάθος εκτιμάται από τους σωστούς γείτονες του ίδιου case:
    #          t = t_πριν + (t_μετά - t_πριν) * S_in / (S_in + S_out)
    #          S_in = αναμενόμενη διάρκεια ως το event, S_out = από το event ως τον επόμενο σωστό γείτονα
    for case, rows in d.groupby("CaseID"):
        idx = list(rows.sort_values("step").index)
        for k, i in enumerate(idx):
            if pd.notna(d.at[i, "fixed"]):
                continue
            before = [j for j in idx[:k] if pd.notna(d.at[j, "fixed"])]
            after = [j for j in idx[k + 1:] if pd.notna(d.at[j, "fixed"])]
            p = before[-1] if before else None
            n = after[0] if after else None
            start = idx.index(p) + 1 if p is not None else 0
            end = idx.index(n) + 1 if n is not None else k + 1
            s_in = expected[idx[start:k + 1]].sum() or 1.0
            s_out = expected[idx[k + 1:end]].sum() or 1.0
            if p is not None and n is not None:
                t = d.at[p, "fixed"] + (d.at[n, "fixed"] - d.at[p, "fixed"]) * (s_in / (s_in + s_out))
            elif p is not None:
                t = d.at[p, "fixed"] + pd.Timedelta(minutes=s_in)
            else:
                t = d.at[n, "fixed"] - pd.Timedelta(minutes=s_out)
            if d.at[i, "error_type"] == "E2_truncated_format":     # ξέρουμε την ώρα: μένουμε μέσα σε αυτήν
                hour = d.at[i, "time_naive"].floor("h")
                t = min(max(t, hour), hour + pd.Timedelta(minutes=59))
            d.at[i, "fixed"] = t.round("min")

    out = d[["CaseID", "Activity", "User", "Cost"]].copy()
    out["Timestamp"] = d["fixed"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out["original_timestamp"] = d["Timestamp"]
    out["error_type"] = d["error_type"]
    out["is_corrected"] = d["error_type"] != ""
    out.attrs["importance"] = importance
    return out[["CaseID", "Activity", "Timestamp", "User", "Cost", "original_timestamp", "error_type", "is_corrected"]]


# ----------------------------------------------------------------------------
# 4. Εκτέλεση
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    truth = pd.read_csv(ROOT / "data" / "synthetic_truth.csv", keep_default_na=False)
    for name, path in LOGS.items():
        out = Path(__file__).resolve().parent / "results" / name
        out.mkdir(parents=True, exist_ok=True)
        d = add_q1_labels(load_log(path), name)

        results, times = {}, []
        for method in ["statistical", "ml"]:
            t0 = time.perf_counter()
            results[method] = repair(d, method)
            times.append({"solution": method, "seconds": round(time.perf_counter() - t0, 3)})
            results[method].to_csv(out / f"repaired_{method}.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(times).to_csv(out / "times.csv", index=False)

        # Πίνακας μόνο με τα λανθασμένα events, οι δύο λύσεις δίπλα-δίπλα
        st, ml = results["statistical"], results["ml"]
        corr = st.loc[st["is_corrected"], ["CaseID", "Activity", "error_type", "original_timestamp"]].copy()
        corr["statistical"] = st.loc[corr.index, "Timestamp"]
        corr["ml"] = ml.loc[corr.index, "Timestamp"]
        corr["ml_minus_statistical_min"] = (pd.to_datetime(corr["ml"]) - pd.to_datetime(corr["statistical"])
                                            ).dt.total_seconds() / 60
        if name == "synthetic":
            corr = corr.merge(truth[["CaseID", "Activity", "true_timestamp"]], on=["CaseID", "Activity"])
            for method in ["statistical", "ml"]:
                corr[f"error_{method}_min"] = (pd.to_datetime(corr[method]) - pd.to_datetime(corr["true_timestamp"])
                                               ).dt.total_seconds() / 60
        corr.to_csv(out / "corrections.csv", index=False, encoding="utf-8-sig")

        print(f"\n===== {name}: {len(corr)} διορθωμένα events =====")
        print(corr.to_string(index=False))
        top = sorted(ml.attrs["importance"].items(), key=lambda x: -x[1])[:4]
        print("Random Forest — σημαντικότερα χαρακτηριστικά:", top)
        print("Χρόνος:", ", ".join(f"{t['solution']} {t['seconds']:.2f} s" for t in times))
        print(f"Αποτελέσματα στο: {out.relative_to(ROOT)}")
