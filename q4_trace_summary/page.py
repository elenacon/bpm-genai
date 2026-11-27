"""
Σελίδα της εφαρμογής για το ΕΡΩΤΗΜΑ 4 — Περίληψη trace με enhancement.
Όλη η λογική είναι στο trace_summary.py. Εδώ μόνο το γραφικό περιβάλλον.
"""
import pandas as pd
import streamlit as st
from openai import OpenAI

from q4_trace_summary.trace_summary import load_tables, summarize_case, trace_facts

llm = st.session_state["llm"]               # τα δύο LLMs από την πλαϊνή στήλη (app.py)
models = {slot: llm[slot]["model"] for slot in llm}
st.title("Ερώτημα 4 — Περίληψη trace με enhancement")
st.caption("Τα στοιχεία του case υπολογίζονται με pandas. Το LLM τα κάνει μόνο κείμενο, "
           "και μετά ελέγχουμε ότι κάθε αριθμός του κειμένου υπάρχει στα στοιχεία.")


@st.cache_data
def get_tables():
    return load_tables()


events, cases = get_tables()
ids = cases["CaseID"].tolist()

c1, c2, c3 = st.columns(3)
case_id = c1.selectbox("Case (trace)", ids, index=ids.index("Case_60") if "Case_60" in ids else 0,
                       help="Το Case_60 είναι καλό παράδειγμα: ένα timestamp του ήταν λάθος και εκτιμήθηκε.")
slot = c2.radio("Μοντέλο", ["A", "B"], horizontal=True, format_func=lambda s: f"{s}: {models[s]}")
language = c3.radio("Γλώσσα", ["English", "Greek"], horizontal=True)

facts = trace_facts(events, cases, case_id)
st.dataframe(pd.DataFrame(facts["steps"]), hide_index=True)

if st.button("Δημιουργία περίληψης", type="primary"):
    if not llm[slot]["api_key"]:
        st.warning(f"Βάλτε API key για {llm[slot]['provider']} στην πλαϊνή στήλη.")
    else:
        with st.spinner("Το LLM γράφει την περίληψη..."):
            try:
                client = OpenAI(api_key=llm[slot]["api_key"], base_url=llm[slot]["base_url"])
                reply = summarize_case(client, models[slot], facts, language)
                st.session_state["q4"] = {**reply, "case_id": case_id}
            except Exception as e:
                st.error(f"Σφάλμα κλήσης στο LLM: {e}")

r = st.session_state.get("q4")
if r and r["case_id"] == case_id:
    st.info(r["text"])
    check = r["check"]
    message = (f"Έλεγχος hallucination: το {check['grounded_pct']}% των αριθμών ({check['numbers']}) "
               "υπάρχει στα στοιχεία του case.")
    if check["unsupported"]:
        st.warning(message + f" Χωρίς στήριξη: {check['unsupported']}")
    else:
        st.success(message)
    st.caption(f"Tokens {r['tokens_in']} in / {r['tokens_out']} out · {r['seconds']:.1f} s")

with st.expander("Τα στοιχεία (JSON) που παίρνει το LLM"):
    st.json(facts)
