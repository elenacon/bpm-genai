"""
ΕΡΩΤΗΜΑ 2 — Petri nets με α-miner, heuristic miner και inductive miner (PM4PY).

Για να φανεί πώς επηρεάζουν τα λάθη τα μοντέλα, κάθε αλγόριθμος τρέχει σε 2 εκδοχές του log:
    raw         όπως θα το διάβαζε το PM4PY χωρίς έλεγχο (με τα λάθη)
    repaired    μετά τη διόρθωση των λαθών timestamp του Ερ. 1 με το Ερ. 5 (Λύση Α, στατιστική)

Η εκφώνηση επιτρέπει να γίνει το Ερ. 5 πριν από το 2. Άρα πρώτα τρέχουν τα:
    python q1_errors/find_errors.py
    python q5_timestamp_repair/repair_without_llm.py

Εκτέλεση (από τον κεντρικό φάκελο, χρειάζεται εγκατεστημένο Graphviz για τις εικόνες):
    python q2_petri_nets/discover_models.py

Γράφει στο q2_petri_nets/results/<log>/:
    petri_<αλγόριθμος>_<εκδοχή>.png    6 Petri nets
    metrics.csv                         fitness, precision, soundness, μέγεθος μοντέλου
"""
import os
import warnings
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")         # χωρίς progress bars στο terminal
import pandas as pd
import pm4py

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
LOGS = {"original": ROOT / "data" / "insurance_claims_log.csv",
        "synthetic": ROOT / "data" / "synthetic_log.csv"}

MINERS = {
    "alpha": pm4py.discover_petri_net_alpha,
    "heuristic": lambda log: pm4py.discover_petri_net_heuristics(log, dependency_threshold=0.5),
    "inductive": pm4py.discover_petri_net_inductive,
}


def to_pm4py(cases, activities, times):
    """Μετατροπή σε μορφή PM4PY. Όσα events δεν έχουν χρόνο αφαιρούνται (όπως κάνει και το PM4PY)."""
    d = pd.DataFrame({"case": cases, "activity": activities,
                      "time": pd.to_datetime(times, format="mixed", errors="coerce")}).dropna()
    return pm4py.format_dataframe(d, case_id="case", activity_key="activity", timestamp_key="time")


def two_logs(name):
    """Οι δύο εκδοχές του log: raw, repaired."""
    raw = pd.read_csv(LOGS[name], dtype=str, keep_default_na=False)
    repaired_file = ROOT / "q5_timestamp_repair" / "results" / name / "repaired_statistical.csv"
    if not repaired_file.exists():
        raise FileNotFoundError("Τρέξτε πρώτα: python q1_errors/find_errors.py "
                                "και python q5_timestamp_repair/repair_without_llm.py")
    fixed = pd.read_csv(repaired_file, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    return {
        "raw": to_pm4py(raw["CaseID"], raw["Activity"], raw["Timestamp"].replace("", None)),
        "repaired": to_pm4py(fixed["CaseID"], fixed["Activity"], fixed["Timestamp"]),
    }


if __name__ == "__main__":
    for name in LOGS:
        out = Path(__file__).resolve().parent / "results" / name
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for log_name, log in two_logs(name).items():
            for miner_name, discover in MINERS.items():
                net, start, end = discover(log)
                pm4py.save_vis_petri_net(net, start, end, str(out / f"petri_{miner_name}_{log_name}.png"))

                fit = pm4py.fitness_token_based_replay(log, net, start, end)      # χωράει το log στο μοντέλο;
                prec = pm4py.precision_token_based_replay(log, net, start, end)   # επιτρέπει κάτι παραπάνω;
                sound = pm4py.check_soundness(net, start, end)[0]                 # τελειώνει πάντα σωστά;
                rows.append({"log": log_name, "miner": miner_name,
                             "variants": len(pm4py.get_variants(log)),
                             "fitness": round(fit["log_fitness"], 3),
                             "precision": round(prec, 3),
                             "fitting_traces_%": round(fit["perc_fit_traces"], 1),
                             "sound": bool(sound),
                             "places": len(net.places), "transitions": len(net.transitions),
                             "silent_transitions": sum(t.label is None for t in net.transitions)})

        metrics = pd.DataFrame(rows)
        metrics.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
        print(f"\n===== {name} =====")
        print(metrics.to_string(index=False))
        print(f"Petri nets και metrics.csv στο: {out.relative_to(ROOT)}")
