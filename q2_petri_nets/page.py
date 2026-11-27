"""
Σελίδα της εφαρμογής για το ΕΡΩΤΗΜΑ 2.
Δείχνει τα αποτελέσματα του discover_models.py (φάκελος results/). Εδώ δεν γίνεται κανένας υπολογισμός.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent / "results"
VERSIONS = {"raw": "Με τα λάθη (raw)", "repaired": "Διορθωμένο (Ερ. 5)"}

st.title("Ερώτημα 2 — Petri nets με α-, heuristic και inductive miner")
st.caption("PM4PY, χωρίς LLM (αρχείο q2_petri_nets/discover_models.py).")

log = st.radio("Log", ["original", "synthetic"], horizontal=True,
               format_func={"original": "Αρχικό log", "synthetic": "Συνθετικό log"}.get)
folder = RESULTS / log
if not (folder / "metrics.csv").exists():
    st.warning("Δεν υπάρχουν αποτελέσματα. Τρέξτε: python q2_petri_nets/discover_models.py")
    st.stop()

st.subheader("Μετρικές των μοντέλων")
st.caption("Fitness: πόσο χωράει το log στο μοντέλο. Precision: αν το μοντέλο επιτρέπει κάτι που δεν υπάρχει στο log. "
           "Sound: κάθε case μπορεί να τελειώσει σωστά.")
st.dataframe(pd.read_csv(folder / "metrics.csv", encoding="utf-8-sig"), hide_index=True)

st.subheader("Τα Petri nets")
miner = st.radio("Αλγόριθμος", ["alpha", "heuristic", "inductive"], horizontal=True,
                 format_func={"alpha": "α-miner", "heuristic": "Heuristic miner", "inductive": "Inductive miner"}.get)
for column, (version, label) in zip(st.columns(2), VERSIONS.items()):
    with column:
        st.markdown(f"**{label}**")
        image = folder / f"petri_{miner}_{version}.png"
        if image.exists():
            st.image(str(image))
