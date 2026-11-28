"""
Ερώτημα 6: πίνακες 2x2 (Μοντέλο A/B x Λύση Α/Β) με την ποιότητα της διόρθωσης, ένας για κάθε μετρική.
Κάθε κελί: μέσος όρος (± τυπική απόκλιση) των εκτελέσεων του Ερ. 5. Υπολογίζονται και οι λύσεις χωρίς LLM.

Σωστές τιμές: στο συνθετικό log το data/synthetic_truth.csv, στο αρχικό τα λάθη του Ερ. 1
(εκεί δεν υπάρχουν Accuracy, Correctness, MAE, γιατί δεν ξέρουμε τη σωστή τιμή).

Εκτέλεση (από τον κεντρικό φάκελο):
    python q6_quality_tables/make_tables.py                       (συνθετικό, χωρίς ετικέτες)
    python q6_quality_tables/make_tables.py --dataset original
    python q6_quality_tables/make_tables.py --labels              (μόνο οι εκτελέσεις με ετικέτες του Ερ. 1)

Γράφει στο q6_quality_tables/results/<log>/: per_run_metrics.csv, without_llm.csv, tables.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOGS = {"original": ROOT / "data" / "insurance_claims_log.csv",
        "synthetic": ROOT / "data" / "synthetic_log.csv"}
Q5 = ROOT / "q5_timestamp_repair" / "results"
ORDER = ["Register Claim", "Verify Documents", "Evaluate Claim", "Approve Claim", "Close Claim"]
KEY = ["CaseID", "Activity"]
SOLUTIONS = {"statistical": "Λύση Α — Στατιστική", "ml": "Λύση Β — Machine Learning"}

# Οι μετρικές (στήλη -> όνομα στους πίνακες). Οι 3 τελευταίες υπάρχουν μόνο με ground truth.
METRICS = {
    "success": "Success (ο κώδικας έτρεξε χωρίς σφάλμα)",
    "accuracy": "Accuracy (% όλων των events σε ±15 λεπτά από τη σωστή τιμή)",
    "precision": "Precision (από όσα άλλαξε, πόσα ήταν λάθος)",
    "recall": "Recall (από τα λάθη, πόσα άλλαξε)",
    "f1": "F1-score",
    "correctness": "Correctness (% λαθών διορθωμένων σε ±15 λεπτά)",
    "mae_min": "MAE (μέση απόκλιση σε λεπτά, στα λάθη)",
    "detection_accuracy": "Detection accuracy ((TP+TN)/όλα τα events)",
    "trace_validity": "Trace validity (% cases με 5 events στη σωστή σειρά)",
    "hallucination": "Hallucination (% γραμμών με επινοημένο περιεχόμενο, μόνο σε όσα άλλαξε η λύση)",
}


# ----------------------------------------------------------------------------
# 1. Δεδομένα
# ----------------------------------------------------------------------------
def load_reference(dataset):
    """Το αρχικό log (με αυστηρή ανάγνωση χρόνου) και η "σωστή απάντηση" για κάθε event (is_error, true_time)."""
    base = pd.read_csv(LOGS[dataset], dtype=str, keep_default_na=False)
    base["Cost"] = base["Cost"].astype(int)
    base["time"] = pd.to_datetime(base["Timestamp"], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    # η αρχική τιμή όπως γράφτηκε ('...T16' -> 16:00), για να δούμε αν η λύση την άλλαξε
    base["orig_time"] = pd.to_datetime(base["Timestamp"].replace("", None), format="mixed", errors="coerce")
    if dataset == "synthetic":
        truth = pd.read_csv(ROOT / "data" / "synthetic_truth.csv", keep_default_na=False)
        base = base.merge(truth[KEY + ["true_timestamp", "error_type"]], on=KEY, how="left")
        base["is_error"] = base["error_type"] != "none"
        base["true_time"] = pd.to_datetime(base["true_timestamp"])
    else:
        errors = pd.read_csv(ROOT / "q1_errors" / "results" / dataset / "errors.csv", encoding="utf-8-sig")
        base["is_error"] = (base.index + 2).isin(errors["row"])
    return base


def load_runs(dataset, with_labels=False):
    """Οι εκτελέσεις του Ερ. 5 (μία γραμμή ανά εκτέλεση) για το log και την επιλογή ετικετών."""
    index = Q5 / dataset / "llm_runs" / "runs.csv"
    if not index.exists():
        return pd.DataFrame()
    runs = pd.read_csv(index, keep_default_na=False)
    return runs[runs["with_labels"].astype(str) == str(bool(with_labels))].reset_index(drop=True)


def read_output(dataset, run_id):
    path = Q5 / dataset / "llm_runs" / "outputs" / f"{run_id}.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None


# ----------------------------------------------------------------------------
# 2. Η βαθμολόγηση ενός διορθωμένου log
# ----------------------------------------------------------------------------
def evaluate(fixed, base, tolerance=15):
    """fixed = διορθωμένο log (CaseID, Activity, Timestamp, User, Cost[, is_corrected]).
    base  = από τη load_reference(). Επιστρέφει dict με όλες τις μετρικές."""
    new = fixed.drop_duplicates(KEY).copy()
    new["new_time"] = pd.to_datetime(new["Timestamp"].astype(str).replace({"": None, "NaT": None, "None": None}),
                                     format="mixed", errors="coerce")
    m = base.merge(new, on=KEY, how="left", suffixes=("", "_new"), indicator=True)
    present = m["_merge"] == "both"
    n = len(m)

    # άλλαξε = άλλος χρόνος από τον αρχικό, ή is_corrected = True
    same_value = (m["new_time"] == m["orig_time"]) | (m["new_time"].isna() & m["orig_time"].isna())
    changed = present & ~same_value
    if "is_corrected" in m:
        changed |= present & m["is_corrected"].astype(str).str.lower().isin(["true", "1"])

    # hallucination: γραμμές που χάθηκαν/προστέθηκαν, αλλαγμένα User/Cost, ή αλλαγμένος χρόνος
    # που δεν διαβάζεται ή πέφτει σε άλλη ημέρα
    dropped = int((~present).sum())
    added = len(fixed) - len(new) + int((~new.set_index(KEY).index.isin(base.set_index(KEY).index)).sum())
    user_new = m["User_new"].astype(str) if "User_new" in m else m["User"]
    cost_new = pd.to_numeric(m["Cost_new"], errors="coerce") if "Cost_new" in m else m["Cost"]
    altered = present & ((user_new != m["User"]) | (cost_new != m["Cost"]))
    unreadable = present & m["new_time"].isna()
    case_day = m.groupby("CaseID")["time"].transform(
        lambda s: s.dt.normalize().mode().iloc[0] if s.notna().any() else pd.NaT)
    wrong_day = present & m["new_time"].notna() & (m["new_time"].dt.normalize() != case_day)
    hallucination = (dropped + added + int((altered | (changed & (unreadable | wrong_day))).sum())) / n
    err = m["is_error"].fillna(False).astype(bool)
    tp, fp = int((changed & err).sum()), int((changed & ~err).sum())
    fn, tn = int((~changed & err).sum()), int((~changed & ~err).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    res = {"precision": precision, "recall": recall,
           "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
           "detection_accuracy": (tp + tn) / n, "hallucination": hallucination,
           "TP": tp, "FP": fp, "FN": fn, "TN": tn, "rows_dropped": dropped, "rows_added": added}

    if "true_time" in m:                                # μόνο στο συνθετικό log
        minutes_off = (m["new_time"] - m["true_time"]).abs().dt.total_seconds() / 60
        close = (minutes_off <= tolerance).fillna(False)
        res["accuracy"] = float(close.mean())
        res["correctness"] = float(close[err].mean())
        res["mae_min"] = float(minutes_off[err].mean())

    # Trace validity: 5 events με έγκυρους, μοναδικούς χρόνους και σωστή σειρά
    valid = 0
    for case, g in m[present].groupby("CaseID"):
        g = g.dropna(subset=["new_time"]).sort_values("new_time")
        valid += list(g["Activity"]) == ORDER and g["new_time"].is_unique
    res["trace_validity"] = valid / m["CaseID"].nunique()
    return res


# ----------------------------------------------------------------------------
# 3. Μετρικές όλων των εκτελέσεων και πίνακες 2×2
# ----------------------------------------------------------------------------
def metrics_per_run(dataset, runs):
    """runs = πίνακας εκτελέσεων. Επιστρέφει έναν πίνακα με τις μετρικές κάθε εκτέλεσης."""
    base = load_reference(dataset)
    rows = []
    for _, r in runs.iterrows():
        row = {k: r[k] for k in ["run_id", "model_slot", "model", "solution", "repetition"]}
        output = read_output(dataset, r["run_id"]) if str(r["success"]) == "True" else None
        row["success"] = float(output is not None)
        if output is not None:
            row.update(evaluate(output, base))
        rows.append(row)
    return pd.DataFrame(rows)


def metrics_without_llm(dataset):
    """Οι δύο λύσεις χωρίς LLM (σημείο αναφοράς)."""
    base = load_reference(dataset)
    rows = []
    for solution, name in SOLUTIONS.items():
        path = Q5 / dataset / f"repaired_{solution}.csv"
        if path.exists():
            fixed = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            rows.append({"solution": name, **evaluate(fixed, base)})
    return pd.DataFrame(rows)


def table_2x2(per_run, metric):
    """Γραμμές = Λύση Α/Β, στήλες = Μοντέλο A/B. Κελί = μέσος όρος (± τυπική απόκλιση αν >1 εκτέλεση)."""
    d = per_run.copy()
    d["column"] = "Μοντέλο " + d["model_slot"].astype(str) + " (" + d["model"].astype(str) + ")"
    g = d.groupby(["solution", "column"])[metric].agg(["mean", "std", "count"])
    cell = g.apply(lambda r: "—" if pd.isna(r["mean"]) else
                   f"{r['mean']:.3f}" + (f" ± {r['std']:.3f}" if r["count"] > 1 else ""), axis=1)
    table = cell.unstack("column").reindex(list(SOLUTIONS)).fillna("—")
    table.index = [SOLUTIONS[s] for s in table.index]
    table.columns.name = None
    return table


def all_tables(per_run):
    return {label: table_2x2(per_run, metric) for metric, label in METRICS.items() if metric in per_run}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(LOGS), default="synthetic")
    ap.add_argument("--labels", action="store_true", help="μόνο οι εκτελέσεις με τις ετικέτες του Ερ. 1")
    a = ap.parse_args()

    out = Path(__file__).resolve().parent / "results" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    reference = metrics_without_llm(a.dataset)
    reference.round(3).to_csv(out / "without_llm.csv", index=False, encoding="utf-8-sig")
    runs = load_runs(a.dataset, a.labels)

    lines = [f"# Ερώτημα 6 — Πίνακες 2×2 ({a.dataset} log, ετικέτες Ερ. 1: {'ναι' if a.labels else 'όχι'})\n"]
    if runs.empty:
        print("Δεν υπάρχουν εκτελέσεις LLM. Τρέξτε πρώτα το Ερ. 5 (σελίδα της εφαρμογής ή "
              "python q5_timestamp_repair/repair_with_llm.py).")
    else:
        per_run = metrics_per_run(a.dataset, runs)
        per_run.round(4).to_csv(out / "per_run_metrics.csv", index=False, encoding="utf-8-sig")
        lines.append(f"Εκτελέσεις: {len(per_run)}. Οι μετρικές ποιότητας υπολογίζονται στις επιτυχημένες εκτελέσεις.\n")
        for label, table in all_tables(per_run).items():
            lines += [f"## {label}\n", table.to_markdown(), ""]
            print(f"\n{label}\n{table.to_string()}")
    lines += ["## Σημείο αναφοράς: οι δύο λύσεις χωρίς LLM\n", reference.round(3).to_markdown(index=False)]
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nΧωρίς LLM:\n" + reference.round(3).to_string(index=False))
    print(f"\nΑποτελέσματα στο: {out.relative_to(ROOT)}")
