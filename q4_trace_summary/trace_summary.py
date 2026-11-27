"""
ΕΡΩΤΗΜΑ 4 — Περίληψη ενός trace (case) με στοιχεία enhancement.

Πώς δουλεύει ("πρώτα τα στοιχεία, μετά το κείμενο"):
    1. trace_facts():    υπολογίζουμε ΜΕ PANDAS όλα τα στοιχεία του case: ποιος έκανε τι, πόσο κράτησε
                         κάθε βήμα σε σύγκριση με το τυπικό, bottleneck, κόστος, ποια timestamps ήταν λάθος.
    2. summarize_case(): το LLM παίρνει ΜΟΝΟ αυτά τα στοιχεία (JSON) και γράφει την περίληψη.
    3. check_numbers():  έλεγχος hallucination: κάθε αριθμός της περίληψης πρέπει να υπάρχει στα στοιχεία.
Enhancement = εμπλουτισμός του trace με χρόνους, κόστος, bottlenecks και ανθρώπους (van der Aalst, 2016).

Η σελίδα της εφαρμογής είναι το page.py. Δοκιμή από το terminal (χρειάζεται OPENAI_API_KEY):
    python q4_trace_summary/trace_summary.py Case_60
"""
import json
import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPAIRED = ROOT / "q5_timestamp_repair" / "results" / "original" / "repaired_statistical.csv"
ORDER = ["Register Claim", "Verify Documents", "Evaluate Claim", "Approve Claim", "Close Claim"]


# ----------------------------------------------------------------------------
# 1. Τα δεδομένα (το διορθωμένο log του Ερ. 5, μαζί με τον τύπο λάθους κάθε event)
# ----------------------------------------------------------------------------
def load_tables():
    log = pd.read_csv(REPAIRED, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    events = log[["CaseID", "Activity", "User", "error_type"]].copy()
    events["Cost"] = log["Cost"].astype(int)
    events["Timestamp"] = pd.to_datetime(log["Timestamp"])
    events["n"] = events["CaseID"].str.replace("Case_", "").astype(int)
    events = events.sort_values(["n", "Timestamp"]).drop(columns="n").reset_index(drop=True)
    events["waiting_min"] = events.groupby("CaseID")["Timestamp"].diff().dt.total_seconds() / 60
    cases = events.groupby("CaseID", sort=False).agg(
        start=("Timestamp", "min"), end=("Timestamp", "max"), total_cost=("Cost", "sum")).reset_index()
    cases["duration_min"] = (cases["end"] - cases["start"]).dt.total_seconds() / 60
    return events, cases


def as_text(minutes):
    """104 -> '1 h 44 min'"""
    minutes = int(round(minutes))
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


# ----------------------------------------------------------------------------
# 2. Τα στοιχεία του case (υπολογισμένα, όχι από το LLM)
# ----------------------------------------------------------------------------
def trace_facts(events, cases, case_id):
    typical = events.groupby("Activity")["waiting_min"].median()          # τυπική διάρκεια κάθε βήματος
    g = events[events["CaseID"] == case_id].sort_values("Timestamp")
    if g.empty:
        raise ValueError(f"Δεν υπάρχει το {case_id}")

    steps = []
    for n, (_, r) in enumerate(g.iterrows(), start=1):
        step = {"stage": n, "activity": r["Activity"], "user": r["User"],
                "completed_at": r["Timestamp"].strftime("%Y-%m-%d %H:%M"), "cost_usd": int(r["Cost"]),
                "timestamp_was_wrong_and_estimated": r["error_type"] != ""}
        if pd.notna(r["waiting_min"]):
            step["duration_text"] = as_text(r["waiting_min"])                 # από το προηγούμενο βήμα
            step["minutes"] = int(round(r["waiting_min"]))
            step["typical_minutes"] = int(round(typical[r["Activity"]]))
        steps.append(step)

    # Bottleneck = το βήμα που ξεπερνά περισσότερο την τυπική του διάρκεια
    timed = [s for s in steps if "minutes" in s]
    worst = max(timed, key=lambda s: s["minutes"] - s["typical_minutes"])
    c = cases[cases["CaseID"] == case_id].iloc[0]
    return {
        "case_id": case_id,
        "registered_by": steps[0]["user"],
        "sequence": " -> ".join(g["Activity"]),
        "follows_standard_order": list(g["Activity"]) == ORDER,
        "total_duration_text": as_text(c["duration_min"]),
        "average_case_duration_text": as_text(cases["duration_min"].mean()),
        "slower_than_pct_of_cases": int(round(100 * (cases["duration_min"] < c["duration_min"]).mean())),
        "total_cost_usd": int(c["total_cost"]),
        "average_case_cost_usd": int(round(cases["total_cost"].mean())),
        "bottleneck": {k: worst[k] for k in ["stage", "activity", "user", "duration_text", "typical_minutes",
                                             "cost_usd", "timestamp_was_wrong_and_estimated"]},
        "steps": steps,
    }


# ----------------------------------------------------------------------------
# 3. Το LLM γράφει την περίληψη
# ----------------------------------------------------------------------------
PROMPT = """You are a process-mining analyst at an insurance company. Turn the facts of ONE claim (JSON) into a
short management summary with process enhancement (times, cost, bottleneck, people).
Rules:
- Use ONLY the facts and numbers in the JSON. Do not calculate new numbers. Use the *_text fields for durations.
- Mention: who registered the claim, how long the main stages took, the bottleneck stage (stage number, activity,
  user, its duration vs the typical minutes), total duration and cost compared with the average,
  and whether the claim followed the standard order.
- If timestamp_was_wrong_and_estimated is true for a step, say that conclusions about that step are uncertain.
- End with ONE concrete recommendation. 5-7 sentences, one paragraph, in {language}.
Example of the style: "This claim was registered by User A, verified within 2 hours, but was under evaluation for
5 days, costing the company $450 in operational overhead. The customer experienced a bottleneck at stage 3." """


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


def check_numbers(text, facts):
    """Έλεγχος hallucination: ποιοι αριθμοί της περίληψης ΔΕΝ υπάρχουν στα στοιχεία."""
    allowed = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", json.dumps(facts))}
    allowed |= {round(a / 60, 1) for a in list(allowed)}          # λεπτά που γράφτηκαν ως ώρες (π.χ. 90 -> 1.5)
    allowed |= set(range(11))                                     # μικροί αριθμοί ("stage 3", "one")
    found = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))]
    unsupported = [x for x in found if not any(abs(x - a) <= 0.5 for a in allowed)]
    grounded = 100 * (1 - len(unsupported) / len(found)) if found else 100.0
    return {"numbers": len(found), "unsupported": unsupported, "grounded_pct": round(grounded)}


def summarize_case(client, model, facts, language="English"):
    """Επιστρέφει: text, tokens_in, tokens_out, seconds, check."""
    reply = ask_llm(client, model, PROMPT.format(language=language),
                    "Facts (JSON):\n" + json.dumps(facts, ensure_ascii=False, indent=1))
    reply["check"] = check_numbers(reply["text"], facts)
    return reply


if __name__ == "__main__":
    import os
    import sys
    from openai import OpenAI
    events, cases = load_tables()
    facts = trace_facts(events, cases, sys.argv[1] if len(sys.argv) > 1 else "Case_60")
    print(json.dumps(facts, ensure_ascii=False, indent=1))
    if os.environ.get("OPENAI_API_KEY"):
        r = summarize_case(OpenAI(), "gpt-4o-mini-2024-07-18", facts)
        print("\n" + r["text"])
        print(f"\nΈλεγχος: {r['check']} · tokens {r['tokens_in']} / {r['tokens_out']} · {r['seconds']:.1f} s")
