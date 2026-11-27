"""
app.py — Η εφαρμογή Streamlit (το "σύστημα στο Web" του Ερωτήματος 8).

Εκτέλεση:   streamlit run app.py

Κάθε ερώτημα έχει τη δική του σελίδα, μέσα στον φάκελό του (q1_errors/page.py, q3_assistant/page.py, ...).
Αυτό το αρχείο κάνει μόνο δύο πράγματα:
    1. Ορίζει τη λίστα με τις σελίδες (st.navigation).
    2. Φτιάχνει την πλαϊνή στήλη με τα δύο LLMs (A και B), σταθερά από τα Secrets (MODEL_A_PROVIDER,
       MODEL_A_NAME, ...). Τα API keys διαβάζονται σιωπηλά από τα Secrets· πεδίο εμφανίζεται μόνο αν λείπει κάποιο.
       Οι σελίδες τα διαβάζουν από το st.session_state["llm"]:
           {"A": {"provider", "model", "base_url", "api_key"}, "B": {...}}

Όλες οι εταιρείες καλούνται με τη βιβλιοθήκη openai, γιατί Anthropic και Google δίνουν
"OpenAI-compatible" διεύθυνση (base_url). Έτσι ο κώδικας των ερωτημάτων είναι ίδιος για κάθε μοντέλο.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))     # ώστε οι σελίδες να βρίσκουν τους φακέλους q1_..., q2_...
st.set_page_config(page_title="BPM-GenAI", layout="wide")


# ----------------------------------------------------------------------------
# Αρχική σελίδα
# ----------------------------------------------------------------------------
def home():
    st.title("Εργασία ΒΡΜ-GenAI — Process Mining & Generative AI")
    st.markdown("Event log ασφαλιστικών απαιτήσεων: **100 cases, 500 events**, 5 δραστηριότητες "
                "(Register → Verify → Evaluate → Approve → Close), 5 χρήστες.")
    st.markdown("""
| Σελίδα | Ερώτημα | Τι κάνει |
|---|---|---|
| **Ερ. 1** | Λάθη στα timestamps | Τα λάθη που βρήκαμε με pandas / PM4PY (χωρίς LLM) και το dotted chart |
| **Ερ. 2** | Petri nets | α-, heuristic και inductive miner, πριν και μετά τη διόρθωση |
| **Ερ. 3** | **Ψηφιακός βοηθός** | Ερωτήσεις σε φυσική γλώσσα → πίνακες και γραφήματα |
| **Ερ. 4** | **Περίληψη trace** | Περίληψη ενός case με enhancement (χρόνοι, κόστος, bottleneck) |
| **Ερ. 5** | **Διόρθωση timestamps** | 2 LLMs × 2 λύσεις (στατιστική / machine learning) |
| **Ερ. 6** | Πίνακες 2×2 ποιότητας | Accuracy, Precision, Recall, Correctness, Hallucination κ.ά. |
| **Ερ. 7** | Χρόνος και κόστος | Δευτερόλεπτα, tokens και $ ανά μοντέλο και λύση |
""")
    llm = st.session_state["llm"]
    st.markdown(f"**Τα δύο LLMs:** Μοντέλο A = `{llm['A']['model']}` ({llm['A']['provider']}), "
                f"Μοντέλο B = `{llm['B']['model']}` ({llm['B']['provider']}).")
    st.info("Για τα Ερωτήματα 3, 4 και 5 χρειάζεται API key (πλαϊνή στήλη). "
            "Οι σελίδες 1, 2, 6 και 7 δείχνουν αποθηκευμένα αποτελέσματα και δουλεύουν χωρίς key.")


# ----------------------------------------------------------------------------
# Οι σελίδες
# ----------------------------------------------------------------------------
pages = {
    "": [st.Page(home, title="Αρχική", default=True)],
    "Process mining (χωρίς LLM)": [
        st.Page("q1_errors/page.py", title="Ερ. 1 — Λάθη στα timestamps", url_path="q1"),
        st.Page("q2_petri_nets/page.py", title="Ερ. 2 — Petri nets", url_path="q2"),
    ],
    "Generative AI": [
        st.Page("q3_assistant/page.py", title="Ερ. 3 — Ψηφιακός βοηθός", url_path="q3"),
        st.Page("q4_trace_summary/page.py", title="Ερ. 4 — Περίληψη trace", url_path="q4"),
        st.Page("q5_timestamp_repair/page.py", title="Ερ. 5 — Διόρθωση timestamps", url_path="q5"),
    ],
    "Σύγκριση": [
        st.Page("q6_quality_tables/page.py", title="Ερ. 6 — Πίνακες ποιότητας 2×2", url_path="q6"),
        st.Page("q7_time_cost/page.py", title="Ερ. 7 — Χρόνος και κόστος", url_path="q7"),
    ],
}
navigation = st.navigation(pages)


# ----------------------------------------------------------------------------
# Πλαϊνή στήλη (κοινή για όλες τις σελίδες)
# ----------------------------------------------------------------------------
# Οι εταιρείες: διεύθυνση (base_url), όνομα του key στα Secrets, προτεινόμενο μοντέλο
PROVIDERS = {
    "OpenAI": {"base_url": None, "secret": "OPENAI_API_KEY", "model": "gpt-4o-mini-2024-07-18"},
    "Anthropic (Claude)": {"base_url": "https://api.anthropic.com/v1/", "secret": "ANTHROPIC_API_KEY",
                           "model": "claude-haiku-5-5"},
    "Google (Gemini)": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                        "secret": "GEMINI_API_KEY", "model": "gemini-3.8-flash"},
    "Άλλο (OpenAI-compatible)": {"base_url": "", "secret": "OTHER_API_KEY", "model": ""},
}
# Τι εμφανίζεται αρχικά. Αλλάζει χωρίς αλλαγή κώδικα από τα Secrets (MODEL_B_PROVIDER, MODEL_B_NAME κ.λπ.)
DEFAULTS = {"A": ("OpenAI", "gpt-4o-mini-2024-07-18"), "B": ("Google (Gemini)", "gemini-3.8-flash")}


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:                                  # δεν υπάρχει αρχείο secrets
        return default


with st.sidebar:
    st.header("Τα δύο LLMs")
    llm = {}
    for slot in ["A", "B"]:
        # Τα μοντέλα είναι σταθερά (από τα Secrets ή τα DEFAULTS), δεν αλλάζουν από την εφαρμογή
        provider = secret(f"MODEL_{slot}_PROVIDER", DEFAULTS[slot][0])
        model = secret(f"MODEL_{slot}_NAME", DEFAULTS[slot][1])
        base_url = PROVIDERS[provider]["base_url"]
        if base_url == "":
            base_url = secret("OTHER_BASE_URL")
        st.markdown(f"**Μοντέλο {slot}:** `{model}`  \n{provider}")
        llm[slot] = {"provider": provider, "model": model, "base_url": base_url or None}

    for provider in dict.fromkeys(llm[s]["provider"] for s in llm):        # ένα key ανά εταιρεία
        key = secret(PROVIDERS[provider]["secret"])
        if not key:                                    # πεδίο εμφανίζεται μόνο αν λείπει το key από τα Secrets
            key = st.text_input(f"{provider} API key", type="password", key=f"key_{provider}")
        for s in llm:
            if llm[s]["provider"] == provider:
                llm[s]["api_key"] = key
    st.session_state["llm"] = llm

navigation.run()
