"""
ΕΡΩΤΗΜΑ 5 — Διόρθωση των timestamps από 2 LLMs, με 2 τρόπους το καθένα (4 συνδυασμοί):

                        Μοντέλο A (OpenAI)    Μοντέλο B (Google Gemini)
    Λύση Α — Στατιστική      συνδυασμός 1          συνδυασμός 2
    Λύση Β — ML              συνδυασμός 3          συνδυασμός 4

Πώς δουλεύει:
    1. Το LLM παίρνει την περιγραφή του προβλήματος, ένα προφίλ των δεδομένων και τις 12 πρώτες γραμμές.
    2. Γράφει μια συνάρτηση repair(df) με τον τρόπο που του ζητάμε (στατιστική ή ML).
    3. Ελέγχουμε τον κώδικα και τον εκτελούμε ΕΔΩ σε όλο το log.
    4. Αν βγάλει σφάλμα, στέλνουμε στο LLM το σφάλμα και τη γραμμή του κώδικα όπου έγινε, και ξαναγράφει
       τον κώδικα (μία φορά). Στο prompt γράφονται και οι εκδόσεις pandas/numpy/scikit-learn της εκτέλεσης.
    5. Αποθηκεύουμε το διορθωμένο log, τον κώδικα, τα tokens και τον χρόνο (results/<log>/llm_runs/).
       Από εκεί τα παίρνουν τα Ερωτήματα 6 (ποιότητα) και 7 (χρόνος και κόστος).

Γιατί κώδικας και όχι "δώσε μου τα σωστά timestamps": 500 γραμμές × 4 συνδυασμοί θα κόστιζαν πολλά tokens,
το LLM θα "επινοούσε" τιμές, και ο κώδικας ελέγχεται και φαίνεται στην αναφορά.

Με την επιλογή "ετικέτες" το LLM παίρνει και τη στήλη q1_error_type με τα λάθη του Ερ. 1,
άρα κάνει μόνο τη διόρθωση. Χωρίς αυτήν, πρέπει να βρει ΚΑΙ να διορθώσει τα λάθη μόνο του.

Η σελίδα της εφαρμογής είναι το page.py. Από το terminal (το key κάθε εταιρείας σε μεταβλητή περιβάλλοντος:
OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY ή OTHER_API_KEY):
    python q5_timestamp_repair/repair_with_llm.py --dataset synthetic --reps 3
(προεπιλογή: A = gpt-4o-mini-2024-07-18 της OpenAI, B = gemini-3.8-flash της Google· αλλάζουν με
 --provider-a/--model-a και --provider-b/--model-b)
"""
import argparse
import ast
import builtins
import importlib
import importlib.metadata
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
LOGS = {"original": ROOT / "data" / "insurance_claims_log.csv",
        "synthetic": ROOT / "data" / "synthetic_log.csv"}
MODELS = {"A": "gpt-4o-mini-2024-07-18", "B": "gemini-3.8-flash"}
# Για το terminal: εταιρεία -> (όνομα στην εφαρμογή, base_url, μεταβλητή περιβάλλοντος με το key)
PROVIDERS = {"openai": ("OpenAI", None, "OPENAI_API_KEY"),
             "anthropic": ("Anthropic (Claude)", "https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY"),
             "gemini": ("Google (Gemini)", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
             "other": ("Άλλο (OpenAI-compatible)", None, "OTHER_API_KEY")}
SOLUTIONS = {"statistical": "Λύση Α — Στατιστική", "ml": "Λύση Β — Machine Learning"}


# ----------------------------------------------------------------------------
# 1. Τα δεδομένα που δίνουμε στη συνάρτηση του LLM
# ----------------------------------------------------------------------------
def load_input(dataset, with_labels=False):
    """Το log όπως είναι στο αρχείο (Timestamp ως κείμενο). Με ετικέτες: + στήλη q1_error_type."""
    df = pd.read_csv(LOGS[dataset], dtype=str, keep_default_na=False)
    df["Cost"] = df["Cost"].astype(int)
    if with_labels:
        errors = pd.read_csv(ROOT / "q1_errors" / "results" / dataset / "errors.csv", encoding="utf-8-sig")
        df["q1_error_type"] = (df.index + 2).map(errors.set_index("row")["error_type"]).fillna("")
    return df


# ----------------------------------------------------------------------------
# 2. Τα prompts: ένα κοινό κομμάτι + ένα για κάθε λύση
# ----------------------------------------------------------------------------
PROMPT = """You are an expert in process mining and event-log data quality. Write ONE Python function:

    def repair(df: pd.DataFrame) -> pd.DataFrame

Input df: an insurance-claims event log, one row per event, with columns
  CaseID (str), Activity (str), Timestamp (str, raw: may be empty, truncated like '2026-09-13T16', or wrong),
  User (str), Cost (int){label_column}
Domain knowledge:
  - The rows of each case are listed in the order the events were recorded. Every case happens within a single
    calendar day.
  - Every case follows the process order: {order}.
  - Some timestamps are wrong: missing, truncated, earlier than the previous row of the same case (negative
    duration), on a wrong day or year, or swapped between two activities: by their timestamps the two
    activities come in an order the process does not allow (e.g. Approve Claim before Evaluate Claim), while the
    values themselves look normal. Your function must {task}.
  - Fix a swapped pair by exchanging its two timestamps, so that the activities follow the process order, and
    mark BOTH rows is_corrected=True. Never change the Activity values.
Output (strict):
  - Exactly the same rows: never add, drop or change CaseID, Activity, User, Cost.
  - Column Timestamp = corrected timestamp as text 'YYYY-MM-DDTHH:MM:SS' for EVERY row.
  - Column is_corrected = True only for rows whose timestamp you changed, else False.
  - Correct timestamps must stay unchanged.
Allowed libraries: pandas, numpy, datetime, re, math{sklearn}. Any other import (e.g. time, os, sys) is rejected
and makes the run fail. No files, network or system access.
Runtime: {versions}. Write code that works with exactly these versions{version_note}.
Reply with ONE ```python block containing the imports and the function. No text outside the code.
{method}"""

METHODS = {
    "statistical": """
METHOD — STATISTICAL (Solution A): use only statistics and rules: robust statistics (median, IQR) of the durations
between consecutive activities, computed from the correct events, rule-based detection, and imputation by
interpolation between the neighbouring valid events of the same case. Do NOT use machine-learning models.""",
    "ml": """
METHOD — MACHINE LEARNING (Solution B): use rules only to DETECT the wrong timestamps. To CORRECT them, train a
scikit-learn regression model (e.g. RandomForestRegressor) on the correct events to predict the duration between
consecutive activities from features such as activity, user, cost and position in the case; then rebuild each
wrong timestamp from its valid neighbours and the predicted durations. Use random_state=42.""",
}


def library_versions(solution):
    """Οι εκδόσεις των βιβλιοθηκών όπου θα τρέξει ο κώδικας (π.χ. στο pandas 3 δεν υπάρχει πια το fillna(method=)).
    Η έκδοση της scikit-learn διαβάζεται από τα metadata, χωρίς να φορτωθεί η βιβλιοθήκη."""
    versions = [f"Python {sys.version.split()[0]}", f"pandas {pd.__version__}", f"numpy {np.__version__}"]
    if solution == "ml":
        try:
            versions.append(f"scikit-learn {importlib.metadata.version('scikit-learn')}")
        except importlib.metadata.PackageNotFoundError:
            pass
    note = (" (e.g. in pandas 3 fillna(method=...) no longer exists: use ffill() / bfill())"
            if int(pd.__version__.split(".")[0]) >= 3 else "")
    return ", ".join(versions), note


def process_order(df):
    """Η κανονική σειρά των βημάτων = το συχνότερο variant του αρχείου (όπως στο Ερ. 1)."""
    return " -> ".join(df.groupby("CaseID", sort=False)["Activity"].apply(tuple).value_counts().index[0])


def build_prompt(solution, df):
    labels = "q1_error_type" in df
    versions, version_note = library_versions(solution)
    system = PROMPT.format(
        label_column=(", q1_error_type (str: error found by our rule-based detector, '' if the timestamp is "
                      "correct; E5_activity_order marks the two rows of a swapped pair; you may trust it)"
                      if labels else ""),
        order=process_order(df),
        task="CORRECT the rows flagged in q1_error_type" if labels else "DETECT and CORRECT them",
        sklearn=", sklearn" if solution == "ml" else "",
        versions=versions, version_note=version_note,
        method=METHODS[solution])
    ts = df["Timestamp"]
    user = (f"Data profile: {len(df)} rows, {df['CaseID'].nunique()} cases, users {sorted(df['User'].unique())}, "
            f"Cost {df['Cost'].min()}-{df['Cost'].max()}, empty Timestamp values: {int((ts == '').sum())}, "
            f"values not in full 'YYYY-MM-DDTHH:MM:SS' format: "
            f"{int((~ts.str.match(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$') & (ts != '')).sum())}.\n"
            f"First 12 rows:\n{df.head(12).to_csv(index=False)}")
    return system, user


# ----------------------------------------------------------------------------
# 3. Κλήση LLM και ασφαλής(-τερη) εκτέλεση του κώδικα
# ----------------------------------------------------------------------------
def ask_llm(client, model, system, user):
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
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


ALLOWED_MODULES = {"pandas", "numpy", "math", "datetime", "re", "statistics", "sklearn", "scipy",
                   "collections", "itertools", "functools", "warnings"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "input", "breakpoint", "exit", "quit", "os", "sys", "subprocess"}
FORBIDDEN_METHODS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "read_csv", "read_pickle", "system"}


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
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in FORBIDDEN_METHODS):
            raise ValueError(f"Δεν επιτρέπεται: .{node.attr}")


# Modules που φορτώνει εσωτερικά η ίδια η Python και ΟΧΙ ο κώδικας του LLM: π.χ. η datetime.strftime() κάνει
# "import time" και η datetime.strptime() "import _strptime" μέσα από τη C, μέσω του __import__ του namespace.
# Χωρίς αυτό, κάθε κώδικας με strftime αποτύγχανε (π.χ. B_ml_r2 της 26/11). Ένα "import time" γραμμένο
# στον ίδιο τον κώδικα του LLM το απορρίπτει ακόμα η check_code().
RUNTIME_MODULES = {"time", "_strptime"}


def safe_import(name, *args, **kwargs):
    if name.split(".")[0] not in ALLOWED_MODULES | RUNTIME_MODULES:
        raise ImportError(f"Δεν επιτρέπεται το module {name}")
    return builtins.__import__(name, *args, **kwargs)


# Οι βαριές βιβλιοθήκες που μπορεί να φορτώσει ο κώδικας του LLM. Φορτώνονται μία φορά ΠΡΙΝ από τη χρονομέτρηση.
# Αλλιώς η πρώτη εκτέλεση ML σε κάθε session (π.χ. Μοντέλο A, επανάληψη 1) θα μετρούσε στο run_seconds και τα ~5 s
# της πρώτης φόρτωσης της scikit-learn, και ο πίνακας χρόνου του Ερ. 7 δεν θα ήταν δίκαιος.
PRELOAD = ["sklearn.ensemble", "sklearn.linear_model", "sklearn.model_selection", "sklearn.preprocessing",
           "sklearn.compose", "sklearn.pipeline", "sklearn.impute", "scipy.stats"]


def preload_libraries():
    """Φορτώνει τις βιβλιοθήκες του PRELOAD. Μετά την πρώτη φορά δεν κοστίζει τίποτα."""
    for name in PRELOAD:
        try:
            importlib.import_module(name)
        except ImportError:                            # αν λείπει κάποια, το σφάλμα θα φανεί στον κώδικα του LLM
            pass


def with_time_limit(func, seconds):
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(func)
    pool.shutdown(wait=False)                          # δεν περιμένουμε έναν κώδικα που "κόλλησε"
    try:
        return future.result(timeout=seconds)
    except FutureTimeout:
        raise TimeoutError(f"ο κώδικας δεν τελείωσε σε {seconds} δευτερόλεπτα")


def run_repair_code(code, df, seconds=120):
    """Ελέγχει τον κώδικα, ορίζει τη repair() και την τρέχει σε ένα αντίγραφο του log."""
    check_code(code)
    allowed_builtins = {k: v for k, v in vars(builtins).items() if k not in FORBIDDEN_NAMES}
    allowed_builtins["__import__"] = safe_import
    namespace = {"__builtins__": allowed_builtins, "pd": pd, "np": np}
    with_time_limit(lambda: exec(compile(code, "<llm_code>", "exec"), namespace), seconds)
    if "repair" not in namespace:
        raise ValueError("ο κώδικας δεν ορίζει συνάρτηση repair(df)")
    out = with_time_limit(lambda: namespace["repair"](df.copy()), seconds)
    if not isinstance(out, pd.DataFrame) or "Timestamp" not in out:
        raise ValueError("η repair() δεν επέστρεψε DataFrame με στήλη Timestamp")
    out = out.copy()
    out["Timestamp"] = out["Timestamp"].astype(str)
    columns = [c for c in ["CaseID", "Activity", "Timestamp", "User", "Cost", "is_corrected"] if c in out]
    return out[columns]


# ----------------------------------------------------------------------------
# 4. Μία εκτέλεση (ένα μοντέλο × μία λύση)
# ----------------------------------------------------------------------------
def llm_repair(client, model, solution, df):
    """solution = 'statistical' ή 'ml'. df από τη load_input().
    Επιστρέφει: output (DataFrame ή None), code, error, attempts, tokens_in, tokens_out, llm_seconds, run_seconds."""
    system, message = build_prompt(solution, df)
    preload_libraries()                                # εκτός χρονομέτρησης (βλ. PRELOAD)
    result = {"output": None, "attempts": 0, "tokens_in": 0, "tokens_out": 0, "llm_seconds": 0.0, "run_seconds": 0.0}
    for attempt in range(2):                           # 1η προσπάθεια + 1 διόρθωση αν αποτύχει
        reply = ask_llm(client, model, system, message)
        result["attempts"] += 1
        result["tokens_in"] += reply["tokens_in"]
        result["tokens_out"] += reply["tokens_out"]
        result["llm_seconds"] += reply["seconds"]
        result["code"] = get_code(reply["text"])
        t0 = time.perf_counter()
        try:
            result["output"] = run_repair_code(result["code"], df)
            result["error"] = None
            result["run_seconds"] += time.perf_counter() - t0
            return result
        except Exception as e:
            result["run_seconds"] += time.perf_counter() - t0
            result["error"] = f"{type(e).__name__}: {e}"
            message += (f"\n\nYour previous code:\n```python\n{result['code']}\n```\nfailed with: {result['error']}"
                        f"{error_location(e, result['code'])}\nReturn a corrected version (one python block).")
    return result


def error_location(exc, code):
    """Σε ποια γραμμή του κώδικα του LLM έγινε το σφάλμα, ώστε η 2η προσπάθεια να ξέρει τι να διορθώσει."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<llm_code>"]
    if not frames:
        return ""
    lines = code.splitlines()
    n = frames[-1].lineno
    text = lines[n - 1].strip() if n and 0 < n <= len(lines) else ""
    return f"\n(at line {n} of your code: {text})" if text else f"\n(at line {n} of your code)"


# ----------------------------------------------------------------------------
# 5. Αποθήκευση και ανάγνωση των εκτελέσεων (results/<log>/llm_runs/)
# ----------------------------------------------------------------------------
def save_run(dataset, slot, model, solution, repetition, with_labels, result, provider="OpenAI"):
    folder = RESULTS / dataset / "llm_runs"
    (folder / "code").mkdir(parents=True, exist_ok=True)
    (folder / "outputs").mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3] + f"_{slot}_{solution}_r{repetition}"
    (folder / "code" / f"{run_id}.py").write_text(result.get("code", ""), encoding="utf-8")
    if result["output"] is not None:
        result["output"].to_csv(folder / "outputs" / f"{run_id}.csv", index=False)
    row = {"run_id": run_id, "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "dataset": dataset,
           "model_slot": slot, "provider": provider, "model": model, "solution": solution, "repetition": repetition,
           "with_labels": bool(with_labels), "success": result["output"] is not None, "error": result["error"] or "",
           "attempts": result["attempts"], "tokens_in": result["tokens_in"], "tokens_out": result["tokens_out"],
           "llm_seconds": round(result["llm_seconds"], 3), "run_seconds": round(result["run_seconds"], 3)}
    index = folder / "runs.csv"
    runs = pd.concat([pd.read_csv(index), pd.DataFrame([row])]) if index.exists() else pd.DataFrame([row])
    runs.to_csv(index, index=False)
    return run_id


def load_runs(dataset):
    """Όλες οι αποθηκευμένες εκτελέσεις ενός log (πίνακας, μία γραμμή ανά εκτέλεση)."""
    index = RESULTS / dataset / "llm_runs" / "runs.csv"
    return pd.read_csv(index, keep_default_na=False) if index.exists() else pd.DataFrame()


def load_run_output(dataset, run_id):
    path = RESULTS / dataset / "llm_runs" / "outputs" / f"{run_id}.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None


def load_run_code(dataset, run_id):
    path = RESULTS / dataset / "llm_runs" / "code" / f"{run_id}.py"
    return path.read_text(encoding="utf-8") if path.exists() else ""


# ----------------------------------------------------------------------------
# 6. Εκτέλεση από το terminal: και οι 4 συνδυασμοί × N επαναλήψεις
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    from openai import OpenAI
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(LOGS), default="synthetic")
    ap.add_argument("--reps", type=int, default=1, help="επαναλήψεις ανά συνδυασμό")
    ap.add_argument("--labels", action="store_true", help="δώσε στο LLM τις ετικέτες λαθών του Ερ. 1")
    ap.add_argument("--provider-a", choices=list(PROVIDERS), default="openai")
    ap.add_argument("--model-a", default=MODELS["A"])
    ap.add_argument("--provider-b", choices=list(PROVIDERS), default="gemini")
    ap.add_argument("--model-b", default=MODELS["B"])
    ap.add_argument("--base-url", default="", help="μόνο για --provider-x other, π.χ. https://api.groq.com/openai/v1")
    ap.add_argument("--slots", default="AB", help="ποια μοντέλα τρέχουν, π.χ. B (για να συμπληρωθούν εκτελέσεις)")
    ap.add_argument("--rep-from", type=int, default=1, help="από ποια επανάληψη ξεκινά η αρίθμηση, π.χ. 3")
    a = ap.parse_args()

    setup = {slot: v for slot, v in {"A": (a.provider_a, a.model_a), "B": (a.provider_b, a.model_b)}.items()
             if slot in a.slots.upper()}
    clients, providers = {}, {}
    for slot, (provider, model) in setup.items():
        name, base_url, env = PROVIDERS[provider]
        clients[slot] = OpenAI(api_key=os.environ[env], base_url=base_url or a.base_url or None)
        providers[slot] = name
    models = {slot: model for slot, (provider, model) in setup.items()}
    df = load_input(a.dataset, a.labels)
    for rep in range(a.rep_from, a.rep_from + a.reps):
        for slot, model in models.items():
            for solution in SOLUTIONS:
                print(f"Μοντέλο {slot} ({model}) · {SOLUTIONS[solution]} · επανάληψη {rep} ...", flush=True)
                try:
                    result = llm_repair(clients[slot], model, solution, df)
                except Exception as e:                       # π.χ. λάθος API key ή όνομα μοντέλου
                    result = {"output": None, "code": "", "error": f"{type(e).__name__}: {e}", "attempts": 0,
                              "tokens_in": 0, "tokens_out": 0, "llm_seconds": 0.0, "run_seconds": 0.0}
                run_id = save_run(a.dataset, slot, model, solution, rep, a.labels, result, providers[slot])
                status = "OK" if result["output"] is not None else f"ΣΦΑΛΜΑ: {result['error']}"
                print(f"    {run_id}: {status} · tokens {result['tokens_in']}/{result['tokens_out']} "
                      f"· {result['llm_seconds'] + result['run_seconds']:.1f} s")
    print(f"\nΑποθηκεύτηκαν στο: {(RESULTS / a.dataset / 'llm_runs').relative_to(ROOT)}")
    print("Επόμενο βήμα: python q6_quality_tables/make_tables.py  και  python q7_time_cost/make_tables.py")
