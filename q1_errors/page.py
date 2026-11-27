"""
Σελίδα της εφαρμογής για το ΕΡΩΤΗΜΑ 1.
Δείχνει τα αποτελέσματα του find_errors.py (φάκελος results/). Εδώ δεν γίνεται κανένας υπολογισμός.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent / "results"

st.title("Ερώτημα 1 — Λάθη στα timestamps")
st.caption("Εντοπισμός με κανόνες pandas και PM4PY, χωρίς LLM (αρχείο q1_errors/find_errors.py). "
           "E1–E4: λάθη στο ίδιο το timestamp. E5: ανεστραμμένα timestamps, που βάζουν τα βήματα σε σειρά "
           "που δεν υπάρχει στη διαδικασία (π.χ. Approve πριν από Evaluate).")

log = st.radio("Log", ["original", "synthetic"], horizontal=True,
               format_func={"original": "Αρχικό log", "synthetic": "Συνθετικό log"}.get)
folder = RESULTS / log
if not (folder / "errors.csv").exists():
    st.warning("Δεν υπάρχουν αποτελέσματα. Τρέξτε: python q1_errors/find_errors.py")
    st.stop()

errors = pd.read_csv(folder / "errors.csv", encoding="utf-8-sig", keep_default_na=False)
summary = pd.read_csv(folder / "summary.csv", encoding="utf-8-sig")

st.metric("Λανθασμένα timestamps", len(errors))
st.subheader("Σύνοψη ανά τύπο λάθους")
st.dataframe(summary, hide_index=True)
st.subheader("Όλα τα λανθασμένα events")
st.dataframe(errors, hide_index=True)
if (folder / "activity_checks.csv").exists():
    st.subheader("Έλεγχοι της στήλης Activity")
    st.dataframe(pd.read_csv(folder / "activity_checks.csv", encoding="utf-8-sig", keep_default_na=False),
                 hide_index=True)

c1, c2 = st.columns([1, 1])
with c1:
    st.subheader("Dotted chart")
    st.image(str(folder / "dotted_chart.png"))
with c2:
    st.subheader("Τι \"βλέπει\" το PM4PY")
    st.caption("Αν το log διαβαστεί χωρίς έλεγχο, τα λάθη δημιουργούν variants που δεν υπάρχουν στο αρχείο.")
    st.dataframe(pd.read_csv(folder / "variants.csv", encoding="utf-8-sig"), hide_index=True)
    if (folder / "xes_check.txt").exists():
        st.subheader("CSV και XES")
        st.write((folder / "xes_check.txt").read_text(encoding="utf-8"))
