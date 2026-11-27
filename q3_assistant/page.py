"""
Σελίδα της εφαρμογής για το ΕΡΩΤΗΜΑ 3 — Ψηφιακός βοηθός.
Όλη η λογική είναι στο assistant.py. Εδώ μόνο το γραφικό περιβάλλον.
"""
import streamlit as st
from openai import OpenAI

from q3_assistant.assistant import EXAMPLES, answer_question, load_tables

llm = st.session_state["llm"]               # τα δύο LLMs από την πλαϊνή στήλη (app.py)
models = {slot: llm[slot]["model"] for slot in llm}
st.title("Ερώτημα 3 — Ψηφιακός βοηθός")
st.caption("Το LLM γράφει κώδικα pandas, ο οποίος εκτελείται εδώ πάνω στο πραγματικό log. "
           "Έτσι οι αριθμοί υπολογίζονται από τα δεδομένα και δεν τους \"μαντεύει\" το LLM.")

c1, c2, c3 = st.columns(3)
slot = c1.radio("Μοντέλο", ["A", "B"], horizontal=True, format_func=lambda s: f"{s}: {models[s]}")
language = c2.radio("Γλώσσα απάντησης", ["English", "Greek"], horizontal=True)
repaired = c3.radio("Δεδομένα", [True, False], horizontal=True,
                    format_func={True: "Διορθωμένο log", False: "Αρχικό log (με λάθη)"}.get)


@st.cache_data
def get_tables(repaired):
    return load_tables(repaired)


events, cases = get_tables(repaired)

example = st.selectbox("Παραδείγματα (τα δύο πρώτα είναι της εκφώνησης)", ["—"] + EXAMPLES)
question = st.text_area("Ερώτηση", "" if example == "—" else example)

if st.button("Ρώτα", type="primary", disabled=not question.strip()):
    if not llm[slot]["api_key"]:
        st.warning(f"Βάλτε API key για {llm[slot]['provider']} στην πλαϊνή στήλη.")
    else:
        with st.spinner("Το LLM γράφει κώδικα..."):
            try:
                client = OpenAI(api_key=llm[slot]["api_key"], base_url=llm[slot]["base_url"])
                st.session_state["q3"] = answer_question(client, models[slot], question,
                                                         events, cases, language)
            except Exception as e:                        # π.χ. λάθος API key ή όνομα μοντέλου
                st.error(f"Σφάλμα κλήσης στο LLM: {e}")

r = st.session_state.get("q3")
if r:
    if r["error"]:
        st.error(f"Ο κώδικας απέτυχε και μετά τη 2η προσπάθεια: {r['error']}")
    else:
        st.success(r["answer"] or "—")
        if r["fig"] is not None:
            st.plotly_chart(r["fig"], width="stretch")
        st.dataframe(r["result"], hide_index=True)
    check = r.get("check")                         # μόνο στις περιλήψεις case (συναρτήσεις του Ερ. 4)
    if check:
        message = (f"Έλεγχος hallucination: το {check['grounded_pct']}% των αριθμών ({check['numbers']}) "
                   "υπάρχει στα στοιχεία του case.")
        if check["unsupported"]:
            st.warning(message + f" Χωρίς στήριξη: {check['unsupported']}")
        else:
            st.success(message)
    if r.get("code"):
        with st.expander("Ο κώδικας που έγραψε το LLM"):
            st.code(r["code"], language="python")
    elif r.get("facts"):
        with st.expander("Τα στοιχεία (JSON) που πήρε το LLM"):
            st.json(r["facts"])
    st.caption(f"Tokens {r['tokens_in']} in / {r['tokens_out']} out · LLM {r['llm_seconds']:.1f} s · "
               f"εκτέλεση {r['run_seconds']:.2f} s · προσπάθειες {r['attempts']}")

with st.expander("Τα δεδομένα που \"βλέπει\" ο κώδικας (events και cases)"):
    st.dataframe(events, hide_index=True, height=250)
    st.dataframe(cases, hide_index=True, height=250)
