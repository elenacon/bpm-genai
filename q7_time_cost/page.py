"""
Σελίδα της εφαρμογής για το ΕΡΩΤΗΜΑ 7 — Χρόνος και κόστος.
Όλη η λογική είναι στο make_tables.py. Διαβάζει τις εκτελέσεις του Ερ. 5 (tokens και δευτερόλεπτα).
"""
import streamlit as st

from q7_time_cost.make_tables import KNOWN_PRICES, add_costs, all_tables, load_runs, times_without_llm

LOG_NAMES = {"synthetic": "Συνθετικό log (με ground truth)", "original": "Αρχικό log"}

st.title("Ερώτημα 7 — Χρόνος και κόστος")
st.caption("Γραμμές: Λύση Α / Λύση Β. Στήλες: Μοντέλο A / Μοντέλο B. Κάθε κελί: μέσος όρος (± τυπική απόκλιση) "
           "των εκτελέσεων του Ερ. 5.")

c1, c2 = st.columns(2)
dataset = c1.radio("Log", list(LOG_NAMES), format_func=LOG_NAMES.get, horizontal=True)
with_labels = c2.radio("Εκτελέσεις", [False, True], horizontal=True,
                       format_func={False: "Χωρίς ετικέτες Ερ. 1", True: "Με ετικέτες Ερ. 1"}.get)

runs = load_runs(dataset, with_labels)
if runs.empty:
    st.info("Δεν υπάρχουν εκτελέσεις. Τρέξτε πρώτα τους συνδυασμούς στη σελίδα του Ερ. 5.")
else:
    # Μία τιμή για κάθε μοντέλο που υπάρχει στις εκτελέσεις
    st.markdown("**Τιμές σε $ ανά 1 εκατομμύριο tokens.** Ελέγξτε τον τρέχοντα τιμοκατάλογο κάθε εταιρείας "
                "και γράψτε την ημερομηνία και την πηγή στην αναφορά.")
    prices = {}
    for column, model in zip(st.columns(max(2, runs["model"].nunique())), sorted(runs["model"].unique())):
        with column:
            st.markdown(f"`{model}`")
            known = KNOWN_PRICES.get(model, (0.0, 0.0))
            p_in = st.number_input("Input", value=float(known[0]), key=f"q7_in_{model}", format="%.2f")
            p_out = st.number_input("Output", value=float(known[1]), key=f"q7_out_{model}", format="%.2f")
            prices[model] = (p_in, p_out)

    runs = add_costs(runs, prices)
    tables = all_tables(runs)
    items = list(tables.items())
    for i in range(0, len(items), 2):                   # δύο πίνακες σε κάθε σειρά
        for column, (label, table) in zip(st.columns(2), items[i:i + 2]):
            with column:
                st.markdown(f"**{label}**")
                st.table(table)
    with st.expander("Χρόνος και κόστος κάθε εκτέλεσης"):
        st.dataframe(runs.drop(columns=["error"]).round(5), hide_index=True)
    st.download_button("Λήψη (CSV)", runs.to_csv(index=False), f"q7_{dataset}_time_cost.csv")

st.subheader("Σημείο αναφοράς: οι δύο λύσεις χωρίς LLM")
st.dataframe(times_without_llm(dataset), hide_index=True)
