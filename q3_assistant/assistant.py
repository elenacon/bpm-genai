"""
Ερώτημα 3: ψηφιακός βοηθός. Ερώτηση σε φυσική γλώσσα -> πίνακας + γράφημα.

    1. Το LLM παίρνει μόνο την περιγραφή των πινάκων (όχι τα δεδομένα).
    2. Γράφει κώδικα pandas που ορίζει result (πίνακας), answer (κείμενο), fig (γράφημα ή None).
    3. Ελέγχουμε τον κώδικα και τον τρέχουμε στα δεδομένα.
    4. Αν βγάλει σφάλμα, ξαναγράφει τον κώδικα μία φορά.

Για αιτήματα περίληψης (π.χ. "Summarize Case_60") χρησιμοποιούνται οι συναρτήσεις του Ερ. 4.

Η σελίδα της εφαρμογής είναι το page.py. Δοκιμή από το terminal (χρειάζεται OPENAI_API_KEY):
    python q3_assistant/assistant.py "Show me all claims handled by User_42 that exceeded $500"
"""
import ast
import builtins
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
REPAIRED = ROOT / "q5_timestamp_repair" / "results" / "original" / "repaired_statistical.csv"
RAW = ROOT / "data" / "insurance_claims_log.csv"

EXAMPLES = [
    "Show me all claims handled by User_42 that exceeded $500",
    "Which activities have the longest waiting times and what is their percentage over the total?",
    "Show me all claims handled by User_B that exceeded $500",
    "Which user handles the most events and with what average cost?",
    "Show the distribution of case durations as a histogram.",
    "Summarize Case_60",
]


# ----------------------------------------------------------------------------
# 1. Τα δεδομένα: πίνακας events και πίνακας cases
# ----------------------------------------------------------------------------
def load_tables(repaired=True):
    """repaired=True: το log μετά τη διόρθωση του Ερ. 5 (προτείνεται).
    repaired=False: το αρχικό log με τα λάθη: κενοί χρόνοι, λάθος σειρά βημάτων, άρα λάθος χρόνοι αναμονής."""
    log = pd.read_csv(REPAIRED if repaired and REPAIRED.exists() else RAW,
                      dtype=str, keep_default_na=False, encoding="utf-8-sig")
    events = log[["CaseID", "Activity", "User"]].copy()
    events["Cost"] = log["Cost"].astype(int)
    events["Timestamp"] = pd.to_datetime(log["Timestamp"].replace("", None), format="mixed", errors="coerce")
    events["n"] = events["CaseID"].str.replace("Case_", "").astype(int)
    events = events.sort_values(["n", "Timestamp"]).drop(columns="n").reset_index(drop=True)
    # waiting_min = λεπτά από το προηγούμενο event του ίδιου case
    events["waiting_min"] = events.groupby("CaseID")["Timestamp"].diff().dt.total_seconds() / 60

    cases = events.groupby("CaseID", sort=False).agg(
        start=("Timestamp", "min"), end=("Timestamp", "max"), total_cost=("Cost", "sum"),
        users=("User", lambda s: ", ".join(sorted(set(s)))),
        variant=("Activity", " -> ".join)).reset_index()
    cases["duration_min"] = (cases["end"] - cases["start"]).dt.total_seconds() / 60
    return events, cases


# ----------------------------------------------------------------------------
# 2. Κλήση του LLM (OpenAI)
# ----------------------------------------------------------------------------
def ask_llm(client, model, system, user):
    """Μία κλήση στο LLM (OpenAI, Claude, Gemini ...: όλα με τη βιβλιοθήκη openai).
    Επιστρέφει το κείμενο, τα tokens και τα δευτερόλεπτα. temperature=0 -> πιο σταθερές απαντήσεις."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    t0 = time.perf_counter()
    try:
        r = client.chat.completions.create(model=model, messages=messages, temperature=0)
    except Exception as e:                 # π.χ. τα νεότερα Claude δεν δέχονται temperature=0
        if "temperature" not in str(e).lower():
            raise
        r = client.chat.completions.create(model=model, messages=messages)
    u = r.usage
    # tokens_out = ό,τι χρεώνεται ως output, μαζί με τα "thinking" tokens όπου υπάρχουν (π.χ. Gemini)
    tokens_out = u.total_tokens - u.prompt_tokens if getattr(u, "total_tokens", None) else u.completion_tokens
    return {"text": r.choices[0].message.content or "", "tokens_in": u.prompt_tokens,
            "tokens_out": tokens_out, "seconds": time.perf_counter() - t0}


def get_code(text):
    """Ο κώδικας μέσα στο ```python ... ``` της απάντησης."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


# ----------------------------------------------------------------------------
# 3. Ασφαλής(-τερη) εκτέλεση του κώδικα του LLM
# ----------------------------------------------------------------------------
ALLOWED_MODULES = {"pandas", "numpy", "math", "datetime", "re", "statistics", "plotly", "collections"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "input", "breakpoint", "exit", "quit", "os", "sys", "subprocess"}
FORBIDDEN_METHODS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "read_csv", "read_pickle", "system"}


# Πλάγιοι δρόμοι προς αρχεία, δίκτυο ή μεταβλητές περιβάλλοντος (π.χ. pd.io.common.os.environ, pd.read_table,
# fig.write_html, df.to_json). Τα .to_* επιτρέπονται μόνο αν είναι μετατροπές μέσα στη μνήμη.
SAFE_TO = {"to_datetime", "to_numeric", "to_timedelta", "to_frame", "to_dict", "to_list", "to_numpy", "to_period",
           "to_records", "to_series", "to_pydatetime", "to_timestamp", "to_flat_index", "to_string"}
BLOCKED_ATTRS = {"io", "os", "sys", "environ", "getenv", "system", "popen", "subprocess", "builtins", "loader", "spec"}


def check_code(code):
    """Απορρίπτει κώδικα που θα μπορούσε να πειράξει αρχεία, δίκτυο ή το σύστημα."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name.split(".")[0] not in ALLOWED_MODULES:
                    raise ValueError(f"Δεν επιτρέπεται το import: {name}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise ValueError(f"Δεν επιτρέπεται: {node.id}")
        elif isinstance(node, ast.Attribute) and (
                node.attr.startswith("__") or node.attr in FORBIDDEN_METHODS or node.attr in BLOCKED_ATTRS
                or node.attr.startswith(("read_", "write_", "save", "load", "fromfile", "tofile"))
                or (node.attr.startswith("to_") and node.attr not in SAFE_TO)):
            raise ValueError(f"Δεν επιτρέπεται: .{node.attr}")


# Modules που φορτώνει εσωτερικά η ίδια η Python, όχι ο κώδικας του LLM: η datetime.strftime() κάνει "import time"
# και η datetime.strptime() "import _strptime" μέσα από τη C, μέσω του __import__ του namespace. Ένα "import time"
# γραμμένο στον ίδιο τον κώδικα του LLM το απορρίπτει ακόμα η check_code().
RUNTIME_MODULES = {"time", "_strptime"}


def safe_import(name, *args, **kwargs):
    if name.split(".")[0] not in ALLOWED_MODULES | RUNTIME_MODULES:
        raise ImportError(f"Δεν επιτρέπεται το module {name}")
    return builtins.__import__(name, *args, **kwargs)


def run_code(code, variables, seconds=60):
    """Ελέγχει και εκτελεί τον κώδικα. Επιστρέφει όλες τις μεταβλητές που όρισε."""
    check_code(code)
    allowed_builtins = {k: v for k, v in vars(builtins).items() if k not in FORBIDDEN_NAMES}
    allowed_builtins["__import__"] = safe_import
    namespace = {"__builtins__": allowed_builtins, **variables}
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(exec, compile(code, "<llm_code>", "exec"), namespace)
    pool.shutdown(wait=False)                          # δεν περιμένουμε έναν κώδικα που "κόλλησε"
    try:
        future.result(timeout=seconds)
    except FutureTimeout:
        raise TimeoutError(f"ο κώδικας δεν τελείωσε σε {seconds} δευτερόλεπτα")
    return namespace


# ----------------------------------------------------------------------------
# 4. Το prompt και η ερώτηση
# ----------------------------------------------------------------------------
PROMPT = """You are a process-mining data analyst. You answer questions about an insurance-claims event log
by writing Python (pandas) code that is executed on the real data. You never guess numbers.

Variables already loaded (do not read files):
- events: one row per event. Columns: CaseID (str), Activity (str), User (str), Cost (int, $ of that event),
  Timestamp (datetime), waiting_min (minutes since the previous event of the same case; NaN for the first event.
  The log has one timestamp per event, so this is waiting + processing time)
- cases: one row per case. Columns: CaseID, start, end, total_cost (sum of Cost, $), users, variant, duration_min
- pd, np, px (plotly.express)

{profile}

Rules:
1. Reply with ONE ```python block and nothing else.
2. The code must create three variables:
   result = a pandas DataFrame with the answer table (sorted, numbers rounded to 2 decimals)
   answer = 1-3 sentences in {language}, built with f-strings from computed values (never type numbers yourself)
   fig    = a plotly figure if a chart helps (bar for rankings and percentages, histogram for distributions),
            otherwise None. Use dark, high-contrast colours, e.g. color_discrete_sequence=['#0B3C5D'].
3. If the question mentions a user, case or activity that does NOT exist, do not invent anything:
   result = empty DataFrame, fig = None, and say in answer which values exist.
4. If the question is ambiguous (e.g. "claims that exceeded $500": one event's Cost or the claim's total_cost?),
   choose the most reasonable meaning and say it in answer.
5. "Percentage over the total" = part / overall sum * 100."""


def data_profile(events, cases):
    return (f"Data profile: {len(events)} events, {len(cases)} cases. "
            f"Activities: {sorted(events['Activity'].unique())}. Users: {sorted(events['User'].unique())}. "
            f"Cost per event: {events['Cost'].min()}-{events['Cost'].max()} $. "
            f"Claim total_cost: {cases['total_cost'].min()}-{cases['total_cost'].max()} $. "
            f"Missing timestamps: {int(events['Timestamp'].isna().sum())}.")


# ----------------------------------------------------------------------------
# 5. Περίληψη ενός case (Ερ. 4 μέσα από τον βοηθό)
# ----------------------------------------------------------------------------
SUMMARY_WORDS = re.compile(r"summar|περίληψ|περιληψ|συνόψ|συνοψ", re.I)
CASE_ID = re.compile(r"\bcase[_ #]*(\d+)\b", re.I)


def summary_case(question):
    """Επιστρέφει 'Case_N' αν η ερώτηση ζητά περίληψη ενός case, αλλιώς None."""
    m = CASE_ID.search(question)
    return f"Case_{int(m.group(1))}" if m and SUMMARY_WORDS.search(question) else None


def summarize_trace(client, model, case_id, language="English"):
    """Χρησιμοποιεί τις συναρτήσεις του Ερ. 4: trace_facts -> summarize_case (με check_numbers).
    Τα στοιχεία έρχονται πάντα από το διορθωμένο log του Ερ. 5, όπως στη σελίδα του Ερ. 4."""
    import plotly.graph_objects as go
    if str(ROOT) not in sys.path:                      # για εκτέλεση από το terminal
        sys.path.insert(0, str(ROOT))
    from q4_trace_summary.trace_summary import load_tables as load_q4_tables, summarize_case, trace_facts

    out = {"kind": "trace_summary", "code": None, "error": None, "attempts": 0, "tokens_in": 0, "tokens_out": 0,
           "llm_seconds": 0.0, "run_seconds": 0.0, "fig": None, "check": None, "facts": None}
    events, cases = load_q4_tables()
    if case_id not in set(cases["CaseID"]):            # δεν υπάρχει: τίποτα επινοημένο, καμία κλήση στο LLM
        numbers = cases["CaseID"].str.replace("Case_", "").astype(int)
        existing = f"Case_{numbers.min()} - Case_{numbers.max()}"
        out.update(result=pd.DataFrame(), answer=(f"Το {case_id} δεν υπάρχει. Υπάρχουν τα {existing}."
                                                  if language == "Greek" else
                                                  f"{case_id} does not exist. Existing cases: {existing}."))
        return out

    facts = trace_facts(events, cases, case_id)
    reply = summarize_case(client, model, facts, language)
    steps = pd.DataFrame(facts["steps"])
    timed = steps.dropna(subset=["minutes"])
    fig = go.Figure([go.Bar(name="This case", x=timed["activity"], y=timed["minutes"], marker_color="#0B3C5D"),
                     go.Bar(name="Typical (median)", x=timed["activity"], y=timed["typical_minutes"],
                            marker_color="#8C8C8C")])
    fig.update_layout(barmode="group", title=f"{case_id}: minutes per stage vs typical", yaxis_title="minutes")
    note = "(Στοιχεία από το διορθωμένο log του Ερ. 5.)" if language == "Greek" else "(Facts from the repaired log of Q5.)"
    out.update(result=steps, answer=reply["text"] + "\n\n" + note, fig=fig,
               check=reply["check"], facts=facts, attempts=1, tokens_in=reply["tokens_in"],
               tokens_out=reply["tokens_out"], llm_seconds=reply["seconds"])
    return out


def answer_question(client, model, question, events, cases, language="English"):
    """Επιστρέφει: answer, result, fig, code, error, attempts, tokens_in, tokens_out, llm_seconds, run_seconds.
    Αίτημα περίληψης case -> summarize_trace() (επιπλέον κλειδιά: kind, check, facts)."""
    case_id = summary_case(question)
    if case_id:
        return summarize_trace(client, model, case_id, language)
    system = PROMPT.format(profile=data_profile(events, cases), language=language)
    message = f"Question: {question}"
    out = {"attempts": 0, "tokens_in": 0, "tokens_out": 0, "llm_seconds": 0.0, "run_seconds": 0.0}
    for attempt in range(2):                           # 1η προσπάθεια + 1 διόρθωση αν αποτύχει
        reply = ask_llm(client, model, system, message)
        out["attempts"] += 1
        out["tokens_in"] += reply["tokens_in"]
        out["tokens_out"] += reply["tokens_out"]
        out["llm_seconds"] += reply["seconds"]
        out["code"] = get_code(reply["text"])
        t0 = time.perf_counter()
        try:
            ns = run_code(out["code"], {"events": events.copy(), "cases": cases.copy(), "pd": pd, "np": np, "px": px})
            if not isinstance(ns.get("result"), pd.DataFrame):
                raise ValueError("ο κώδικας δεν όρισε τη μεταβλητή result ως DataFrame")
            out.update(result=ns["result"], answer=str(ns.get("answer", "")), fig=ns.get("fig"), error=None)
            out["run_seconds"] += time.perf_counter() - t0
            return out
        except Exception as e:
            out["run_seconds"] += time.perf_counter() - t0
            out.update(result=None, answer="", fig=None, error=f"{type(e).__name__}: {e}")
            message = (f"Question: {question}\n\nYour previous code:\n```python\n{out['code']}\n```\n"
                       f"failed with: {out['error']}\nReturn a corrected version (one python block).")
    return out


if __name__ == "__main__":
    import os
    import sys
    from openai import OpenAI
    question = sys.argv[1] if len(sys.argv) > 1 else EXAMPLES[0]
    events, cases = load_tables()
    r = answer_question(OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "gpt-4o-mini-2024-07-18", question, events, cases)
    print(r["code"], "\n")
    print(r["error"] or r["answer"])
    if r["result"] is not None:
        print(r["result"].to_string(index=False))
    print(f"\nTokens {r['tokens_in']} in / {r['tokens_out']} out, {r['llm_seconds']:.1f} s, προσπάθειες {r['attempts']}")
