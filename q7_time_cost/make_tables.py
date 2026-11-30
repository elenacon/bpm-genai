"""
ΕΡΩΤΗΜΑ 7 — Σύγκριση χρόνου (seconds) και κόστους (tokens, $) των LLMs και των δύο λύσεων.

Ίδια μορφή με το Ερ. 6: για κάθε μέγεθος ένας πίνακας 2×2
(γραμμές: Λύση Α / Λύση Β, στήλες: Μοντέλο A / Μοντέλο B), μέσος όρος ± τυπική απόκλιση.

    llm_seconds    χρόνος μέχρι να απαντήσει το LLM (όλες οι προσπάθειες)
    run_seconds    χρόνος εκτέλεσης του κώδικα που έγραψε το LLM (οι βιβλιοθήκες φορτώνονται πριν από
                   τη χρονομέτρηση: PRELOAD στο q5_timestamp_repair/repair_with_llm.py)
    total_seconds  το άθροισμα των δύο
    tokens_in / tokens_out / tokens_total   όπως τα επιστρέφει το OpenAI API
    cost_usd       tokens_in × τιμή_input / 1.000.000  +  tokens_out × τιμή_output / 1.000.000
    attempts       πόσες κλήσεις χρειάστηκαν (1 ή 2 με τη διόρθωση)

Τα δεδομένα έρχονται από το Ερ. 5 (q5_timestamp_repair/results/<log>/llm_runs/runs.csv).
Ως σημείο αναφοράς: ο χρόνος των δύο λύσεων χωρίς LLM (0 tokens, 0 $).

Εκτέλεση (από τον κεντρικό φάκελο). Οι τιμές των γνωστών μοντέλων είναι στο KNOWN_PRICES.
Για άλλο μοντέλο, ή για να αλλάξετε τιμή ($ ανά 1M tokens "input,output"):
    python q7_time_cost/make_tables.py
    python q7_time_cost/make_tables.py --price "claude-haiku-5-5=0.10,0.50" --price "gemini-3.8-flash=0.75,3.75"

Γράφει στο q7_time_cost/results/<log>/: per_run_costs.csv, tables.md
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
Q5 = ROOT / "q5_timestamp_repair" / "results"
SOLUTIONS = {"statistical": "Λύση Α — Στατιστική", "ml": "Λύση Β — Machine Learning"}
# $ ανά 1M tokens (input, output), όπως ίσχυαν τον Νοέμβριο 2026. Πηγή: σελίδες τιμών OpenAI και Google.
KNOWN_PRICES = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "gpt-4o-2024-11-20": (2.50, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),        # για prompts έως 100k tokens
    "claude-sonnet-5-5": (2.00, 10.00),
    "gemini-3.8-flash": (0.75, 3.75),        # έως 31/12/2026, μετά 1.50 / 7.50
}

QUANTITIES = {
    "total_seconds": "Συνολικός χρόνος (s)",
    "llm_seconds": "Χρόνος απάντησης LLM (s)",
    "run_seconds": "Χρόνος εκτέλεσης κώδικα (s)",
    "tokens_in": "Input tokens",
    "tokens_out": "Output tokens",
    "tokens_total": "Σύνολο tokens",
    "cost_usd": "Κόστος ($)",
    "attempts": "Κλήσεις LLM (προσπάθειες)",
}


def load_runs(dataset, with_labels=False):
    index = Q5 / dataset / "llm_runs" / "runs.csv"
    if not index.exists():
        return pd.DataFrame()
    runs = pd.read_csv(index, keep_default_na=False)
    return runs[runs["with_labels"].astype(str) == str(bool(with_labels))].reset_index(drop=True)


def add_costs(runs, prices):
    """prices = {όνομα μοντέλου: (input, output)} σε $ ανά 1M tokens. Μοντέλο χωρίς τιμή -> κόστος κενό."""
    d = runs.copy()
    d["total_seconds"] = d["llm_seconds"] + d["run_seconds"]
    d["tokens_total"] = d["tokens_in"] + d["tokens_out"]
    p_in = d["model"].map(lambda m: prices.get(m, (None, None))[0]).astype(float)
    p_out = d["model"].map(lambda m: prices.get(m, (None, None))[1]).astype(float)
    d["cost_usd"] = (d["tokens_in"] * p_in + d["tokens_out"] * p_out) / 1_000_000
    return d


def table_2x2(runs, quantity):
    d = runs.copy()
    d["column"] = "Μοντέλο " + d["model_slot"].astype(str) + " (" + d["model"].astype(str) + ")"
    g = d.groupby(["solution", "column"])[quantity].agg(["mean", "std", "count"])
    digits = 5 if quantity == "cost_usd" else (0 if quantity.startswith("tokens") else 2)
    cell = g.apply(lambda r: "—" if pd.isna(r["mean"]) else
                   f"{r['mean']:.{digits}f}" + (f" ± {r['std']:.{digits}f}" if r["count"] > 1 else ""), axis=1)
    table = cell.unstack("column").reindex(list(SOLUTIONS)).fillna("—")
    table.index = [SOLUTIONS[s] for s in table.index]
    table.columns.name = None
    return table


def all_tables(runs):
    return {label: table_2x2(runs, q) for q, label in QUANTITIES.items()}


def times_without_llm(dataset):
    path = Q5 / dataset / "times.csv"
    if not path.exists():
        return pd.DataFrame()
    t = pd.read_csv(path)
    t["solution"] = t["solution"].map(SOLUTIONS)
    return t.assign(tokens=0, cost_usd=0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["original", "synthetic"], default="synthetic")
    ap.add_argument("--labels", action="store_true", help="μόνο οι εκτελέσεις με τις ετικέτες του Ερ. 1")
    ap.add_argument("--price", action="append", default=[], help="'μοντέλο=input,output' σε $ ανά 1M tokens")
    a = ap.parse_args()
    prices = dict(KNOWN_PRICES)
    for item in a.price:
        model, values = item.split("=")
        prices[model.strip()] = tuple(map(float, values.split(",")))

    out = Path(__file__).resolve().parent / "results" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    reference = times_without_llm(a.dataset)
    lines = [f"# Ερώτημα 7 — Χρόνος και κόστος ({a.dataset} log, ετικέτες Ερ. 1: {'ναι' if a.labels else 'όχι'})\n",
             "Τιμές ($ / 1M tokens, input / output): "
             + ", ".join(f"{m} {p[0]} / {p[1]}" for m, p in prices.items()) + "\n"]
    runs = load_runs(a.dataset, a.labels)
    if runs.empty:
        print("Δεν υπάρχουν εκτελέσεις LLM. Τρέξτε πρώτα το Ερ. 5.")
    else:
        runs = add_costs(runs, prices)
        runs.drop(columns=["error"]).to_csv(out / "per_run_costs.csv", index=False, encoding="utf-8-sig")
        for label, table in all_tables(runs).items():
            lines += [f"## {label}\n", table.to_markdown(), ""]
            print(f"\n{label}\n{table.to_string()}")
    if not reference.empty:
        lines += ["## Σημείο αναφοράς: οι δύο λύσεις χωρίς LLM\n", reference.to_markdown(index=False)]
        print("\nΧωρίς LLM:\n" + reference.to_string(index=False))
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nΑποτελέσματα στο: {out.relative_to(ROOT)}")
