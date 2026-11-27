"""
Σελίδα της εφαρμογής για το ΕΡΩΤΗΜΑ 5 — Διόρθωση timestamps με 2 LLMs × 2 λύσεις.
Όλη η λογική είναι στο repair_with_llm.py. Εδώ μόνο το γραφικό περιβάλλον.
Κάθε εκτέλεση αποθηκεύεται στο results/<log>/llm_runs/, από όπου τη διαβάζουν οι σελίδες 6 και 7.
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import OpenAI

from q5_timestamp_repair.repair_with_llm import (SOLUTIONS, llm_repair, load_input, load_run_code,
                                                 load_run_output, load_runs, save_run)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
LOG_NAMES = {"synthetic": "Συνθετικό log (με ground truth)", "original": "Αρχικό log"}
SHORT = {"statistical": "Λύση Α (Στατ.)", "ml": "Λύση Β (ML)"}

llm = st.session_state["llm"]               # τα δύο LLMs από την πλαϊνή στήλη (app.py)
models = {slot: llm[slot]["model"] for slot in llm}
st.title("Ερώτημα 5 — Διόρθωση timestamps: 2 LLMs × 2 λύσεις")
st.markdown("""
Κάθε μοντέλο λύνει το πρόβλημα **με δύο τρόπους**. Άρα έχουμε **4 συνδυασμούς**:

| | **Μοντέλο A** | **Μοντέλο B** |
|---|---|---|
| **Λύση Α — Στατιστική** (διάμεσος, IQR, παρεμβολή) | 1 | 2 |
| **Λύση Β — Machine Learning** (π.χ. Random Forest) | 3 | 4 |

Το LLM γράφει μια συνάρτηση `repair(df)`. Την εκτελούμε εδώ σε όλο το log και κρατάμε το διορθωμένο log,
τον κώδικα, τα tokens και τον χρόνο. Αν ο κώδικας βγάλει σφάλμα, το LLM τον ξαναγράφει μία φορά.
""")

c1, c2 = st.columns(2)
dataset = c1.radio("Log", list(LOG_NAMES), format_func=LOG_NAMES.get, horizontal=True)
with_labels = c2.checkbox("Δώσε στο LLM τα λάθη που βρήκε το Ερ. 1 (ετικέτες)", value=False,
                          help="Χωρίς ετικέτες το LLM πρέπει να ΒΡΕΙ και να ΔΙΟΡΘΩΣΕΙ τα λάθη μόνο του. "
                               "Με ετικέτες κάνει μόνο τη διόρθωση.")

# ----------------------------------------------------------------------------
# 1. Εκτέλεση
# ----------------------------------------------------------------------------
st.subheader("1. Εκτέλεση")
c1, c2, c3 = st.columns(3)
slots = c1.multiselect("Μοντέλα", ["A", "B"], default=["A", "B"], format_func=lambda s: f"Μοντέλο {s}",
                       help=f"A = {models['A']}, B = {models['B']}")
solutions = c2.multiselect("Λύσεις", list(SOLUTIONS), default=list(SOLUTIONS), format_func=SHORT.get)
reps = c3.number_input("Επαναλήψεις ανά συνδυασμό", 1, 5, 1)
jobs = [(rep, slot, solution) for rep in range(1, reps + 1) for slot in slots for solution in solutions]

if st.button(f"Εκτέλεση ({len(jobs)} εκτελέσεις)", type="primary", disabled=not jobs):
    missing = [slot for slot in slots if not llm[slot]["api_key"]]
    if missing:
        st.warning("Βάλτε API key στην πλαϊνή στήλη για: " + ", ".join(llm[s]["provider"] for s in missing))
    else:
        clients = {slot: OpenAI(api_key=llm[slot]["api_key"], base_url=llm[slot]["base_url"]) for slot in slots}
        df = load_input(dataset, with_labels)
        bar = st.progress(0.0)
        for n, (rep, slot, solution) in enumerate(jobs):
            bar.progress(n / len(jobs), text=f"Μοντέλο {slot} · {SOLUTIONS[solution]} · επανάληψη {rep}")
            try:
                result = llm_repair(clients[slot], models[slot], solution, df)
            except Exception as e:                       # π.χ. λάθος API key ή όνομα μοντέλου
                result = {"output": None, "code": "", "error": f"{type(e).__name__}: {e}", "attempts": 0,
                          "tokens_in": 0, "tokens_out": 0, "llm_seconds": 0.0, "run_seconds": 0.0}
            save_run(dataset, slot, models[slot], solution, rep, with_labels, result, llm[slot]["provider"])
        bar.progress(1.0, text="Ολοκληρώθηκε")

runs = load_runs(dataset)
if not runs.empty:
    runs = runs[runs["with_labels"].astype(str) == str(with_labels)]
if runs.empty:
    st.info("Δεν υπάρχουν ακόμη εκτελέσεις για αυτό το log και αυτή την επιλογή ετικετών.")
    st.stop()

# ----------------------------------------------------------------------------
# 2. Οι 4 λύσεις δίπλα-δίπλα (η τελευταία επιτυχημένη εκτέλεση κάθε συνδυασμού)
# ----------------------------------------------------------------------------
st.subheader("2. Οι λύσεις δίπλα-δίπλα")
st.caption("Μόνο τα events που ήταν λάθος ή που άλλαξε κάποια λύση. Δείχνεται η τελευταία επιτυχημένη εκτέλεση "
           "κάθε συνδυασμού.")
table = pd.read_csv(ROOT / "data" / ("synthetic_log.csv" if dataset == "synthetic" else "insurance_claims_log.csv"),
                    dtype=str, keep_default_na=False)[["CaseID", "Activity", "Timestamp"]]
table = table.rename(columns={"Timestamp": "Αρχική τιμή"})
errors = pd.read_csv(ROOT / "q1_errors" / "results" / dataset / "errors.csv", encoding="utf-8-sig")
table.insert(2, "Λάθος (Ερ. 1)", (table.index + 2).map(errors.set_index("row")["error_type"]).fillna(""))
show = table["Λάθος (Ερ. 1)"] != ""

for slot in ["A", "B"]:
    for solution in SOLUTIONS:
        done = runs[(runs["model_slot"] == slot) & (runs["solution"] == solution) & (runs["success"].astype(str) == "True")]
        if done.empty:
            continue
        output = load_run_output(dataset, done.iloc[-1]["run_id"])
        times = pd.to_datetime(output["Timestamp"], format="mixed", errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%S")
        values = table[["CaseID", "Activity"]].merge(output[["CaseID", "Activity"]].assign(t=times.fillna("μη έγκυρο"))
                                                     .drop_duplicates(["CaseID", "Activity"]),
                                                     on=["CaseID", "Activity"], how="left")["t"].fillna("λείπει")
        column = f"Μοντέλο {slot} · {SHORT[solution]}"
        table[column] = values.values
        show |= table[column] != table["Αρχική τιμή"]

if dataset == "synthetic":
    truth = pd.read_csv(ROOT / "data" / "synthetic_truth.csv", keep_default_na=False)
    table = table.merge(truth[["CaseID", "Activity", "true_timestamp"]], on=["CaseID", "Activity"], how="left")
    table = table.rename(columns={"true_timestamp": "Σωστή τιμή (ground truth)"})
st.dataframe(table[show.values], hide_index=True)

# ----------------------------------------------------------------------------
# 3. Όλες οι εκτελέσεις: κώδικας, σφάλματα, λήψη
# ----------------------------------------------------------------------------
st.subheader("3. Όλες οι εκτελέσεις")
columns = ["run_id", "model_slot", "provider", "model", "solution", "repetition", "success", "attempts",
           "tokens_in", "tokens_out", "llm_seconds", "run_seconds", "error"]
st.dataframe(runs[[c for c in columns if c in runs]], hide_index=True)
run_id = st.selectbox("Δείτε τον κώδικα μιας εκτέλεσης", runs["run_id"].tolist()[::-1])
chosen = runs[runs["run_id"] == run_id].iloc[0]
if chosen["error"]:
    st.error(f"Σφάλμα: {chosen['error']}")
st.code(load_run_code(dataset, run_id) or "(δεν υπάρχει κώδικας)", language="python")
output = load_run_output(dataset, run_id)
if output is not None:
    st.download_button("Λήψη του διορθωμένου log (CSV)", output.to_csv(index=False), f"{run_id}.csv")

with st.expander("Σημείο αναφοράς: οι δύο λύσεις χωρίς LLM (repair_without_llm.py)"):
    path = RESULTS / dataset / "corrections.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False), hide_index=True)
    else:
        st.write("Τρέξτε: python q5_timestamp_repair/repair_without_llm.py")
