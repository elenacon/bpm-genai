"""
Σελίδα της εφαρμογής για το ΕΡΩΤΗΜΑ 6 — Πίνακες 2×2 ποιότητας.
Όλη η λογική είναι στο make_tables.py. Διαβάζει τις εκτελέσεις του Ερ. 5 και τις βαθμολογεί.
"""
import streamlit as st

from q6_quality_tables.make_tables import METRICS, all_tables, load_runs, metrics_per_run, metrics_without_llm

LOG_NAMES = {"synthetic": "Συνθετικό log (με ground truth)", "original": "Αρχικό log"}

st.title("Ερώτημα 6 — Πίνακες 2×2: ποιότητα της διόρθωσης")
st.caption("Γραμμές: Λύση Α / Λύση Β. Στήλες: Μοντέλο A / Μοντέλο B. Κάθε κελί: μέσος όρος (± τυπική απόκλιση) "
           "των εκτελέσεων του Ερ. 5. Οι μετρικές ποιότητας υπολογίζονται στις επιτυχημένες εκτελέσεις.")

c1, c2 = st.columns(2)
dataset = c1.radio("Log", list(LOG_NAMES), format_func=LOG_NAMES.get, horizontal=True)
with_labels = c2.radio("Εκτελέσεις", [False, True], horizontal=True,
                       format_func={False: "Χωρίς ετικέτες Ερ. 1", True: "Με ετικέτες Ερ. 1"}.get)
if dataset == "original":
    st.warning("Στο αρχικό log δεν ξέρουμε τη σωστή τιμή των λανθασμένων timestamps. Ως \"σωστά\" θεωρούνται τα "
               "λάθη του Ερ. 1, και δεν υπολογίζονται Accuracy, Correctness και MAE.")

runs = load_runs(dataset, with_labels)
if runs.empty:
    st.info("Δεν υπάρχουν εκτελέσεις. Τρέξτε πρώτα τους συνδυασμούς στη σελίδα του Ερ. 5.")
else:
    per_run = metrics_per_run(dataset, runs)
    st.caption(f"Εκτελέσεις: {len(per_run)}")
    tables = all_tables(per_run)
    items = list(tables.items())
    for i in range(0, len(items), 2):                   # δύο πίνακες σε κάθε σειρά
        for column, (label, table) in zip(st.columns(2), items[i:i + 2]):
            with column:
                st.markdown(f"**{label}**")
                st.table(table)
    with st.expander("Οι μετρικές κάθε εκτέλεσης"):
        st.dataframe(per_run.round(3), hide_index=True)
    st.download_button("Λήψη (CSV)", per_run.to_csv(index=False), f"q6_{dataset}_metrics.csv")

st.subheader("Σημείο αναφοράς: οι δύο λύσεις χωρίς LLM")
reference = metrics_without_llm(dataset)
st.dataframe(reference[["solution"] + [m for m in METRICS if m in reference]].round(3), hide_index=True)

with st.expander("Ορισμοί των μετρικών"):
    st.markdown("\n".join(f"- **{label}**" for label in METRICS.values()))
    st.markdown("Ανοχή για Accuracy και Correctness: **±15 λεπτά** από τη σωστή τιμή. "
                "Ένα event μετρά ως \"αλλαγμένο\" αν ο χρόνος του διαφέρει από την αρχική τιμή όπως γράφτηκε "
                "(π.χ. '...T16' = 16:00) ή αν η λύση το δηλώνει στο is_corrected. "
                "Hallucination: γραμμές που χάθηκαν ή προστέθηκαν, αλλαγμένα User/Cost, και σε όσα events άλλαξε "
                "η λύση, χρόνοι που δεν διαβάζονται ή πέφτουν σε άλλη ημέρα από την ημέρα του case. "
                "Ένα λάθος που έμεινε όπως ήταν δεν είναι hallucination (μετρά στο Recall).")
