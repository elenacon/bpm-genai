"""
ΕΡΩΤΗΜΑ 1 — Εντοπισμός και εξήγηση των λαθών στα timestamps.
Μόνο pandas και PM4PY, ΧΩΡΙΣ LLM (όπως ζητά η εκφώνηση).
Ελέγχονται τα ίδια τα timestamps (E1–E4) και η σειρά των δραστηριοτήτων που δίνουν (E5):
αν με βάση τους χρόνους τα βήματα έρχονται σε σειρά που δεν υπάρχει στη διαδικασία, τα timestamps είναι ανεστραμμένα.

Εκτέλεση (από τον κεντρικό φάκελο):
    python q1_errors/find_errors.py

Τρέχει και στα δύο logs (αρχικό και συνθετικό) και γράφει στο q1_errors/results/<log>/:
    errors.csv          ένα λανθασμένο event ανά γραμμή, με τύπο λάθους και εξήγηση
    summary.csv         πόσα λάθη ανά τύπο και σε ποια cases
    activity_checks.csv έλεγχοι της στήλης Activity (άγνωστα ονόματα, βήματα που λείπουν, διπλά βήματα)
    variants.csv        variants όπως είναι στο αρχείο και όπως τα "βλέπει" το PM4PY
    dotted_chart.png    dotted chart με τα λάθη σημειωμένα
    xes_check.txt       (μόνο στο αρχικό) σύγκριση CSV με XES

Το errors.csv το χρησιμοποιούν μετά τα Ερωτήματα 2, 5 και 6.
"""
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
LOGS = {"original": ROOT / "data" / "insurance_claims_log.csv",
        "synthetic": ROOT / "data" / "synthetic_log.csv"}

FULL_FORMAT = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$"           # π.χ. 2026-09-01T12:53:00

EXPLAIN = {
    "E1_missing": "Κενό timestamp: το event δεν μπορεί να τοποθετηθεί στον χρόνο και το PM4PY το διαγράφει.",
    "E2_truncated_format": "Λείπουν τα λεπτά (π.χ. '2026-09-13T16'). Διαβάζεται ως 16:00, άρα μπορεί να απέχει έως 59 λεπτά.",
    "E3_negative_duration": "Το timestamp είναι πριν από το προηγούμενο event του case: αρνητική διάρκεια.",
    "E4_extreme_outlier": "Η ημερομηνία διαφέρει από την ημέρα του case (μετατόπιση ημερών ή λάθος έτος).",
    "E5_activity_order": "Τα timestamps δύο βημάτων είναι ανεστραμμένα: με αυτούς τους χρόνους τα βήματα γίνονται "
                         "σε σειρά που δεν υπάρχει στη διαδικασία (π.χ. Approve πριν από Evaluate).",
}


# ----------------------------------------------------------------------------
# 1. Φόρτωση
# ----------------------------------------------------------------------------
def load_log(path):
    """Διαβάζει το CSV ΩΣ ΚΕΙΜΕΝΟ, ώστε το pandas να μη "διορθώσει" σιωπηλά κανένα λάθος."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["Timestamp"] = df["Timestamp"].str.strip()
    df["Cost"] = df["Cost"].astype(int)
    df["row"] = df.index + 2                                    # γραμμή στο αρχείο (η 1η είναι οι τίτλοι)
    df["case_num"] = df["CaseID"].str.replace("Case_", "").astype(int)
    # time       = αυστηρή ανάγνωση: μόνο τα πλήρη timestamps, τα υπόλοιπα γίνονται NaT
    full = df["Timestamp"].str.match(FULL_FORMAT)
    df["time"] = pd.to_datetime(df["Timestamp"].where(full), format="%Y-%m-%dT%H:%M:%S")
    # time_naive = "χαλαρή" ανάγνωση, όπως θα το διάβαζε το PM4PY ('T16' -> 16:00)
    df["time_naive"] = pd.to_datetime(df["Timestamp"].replace("", None), format="mixed", errors="coerce")
    return df


# ----------------------------------------------------------------------------
# 2. Οι κανόνες
# ----------------------------------------------------------------------------
def standard_order(df):
    """Η κανονική σειρά των βημάτων = το συχνότερο variant του αρχείου (βγαίνει από τα δεδομένα, όχι hardcoded)."""
    return list(df.groupby("CaseID", sort=False)["Activity"].apply(tuple).value_counts().index[0])


def find_errors(df):
    """Προσθέτει τις στήλες error_type ('' = σωστό), explanation και detail.

    E1–E4 κοιτούν το ίδιο το timestamp (και τη σειρά των γραμμών στο αρχείο).
    E5 κοιτά τη σειρά των δραστηριοτήτων που προκύπτει από τους (κατά τα άλλα σωστούς) χρόνους.
    Κάθε event παίρνει το πολύ έναν τύπο λάθους. Οι κανόνες τρέχουν με αυτή τη σειρά,
    ώστε ένα λάθος να μη "μολύνει" τον έλεγχο του επόμενου:
        E1 κενό -> E2 ελλιπής μορφή -> E4 λάθος ημέρα -> E3 αρνητική διάρκεια -> E5 ανεστραμμένα βήματα
    """
    df = df.copy()
    df["error_type"] = ""
    df["detail"] = ""

    # E1: κενό timestamp
    df.loc[df["Timestamp"] == "", "error_type"] = "E1_missing"

    # E2: υπάρχει τιμή, αλλά όχι πλήρης (η αυστηρή ανάγνωση έδωσε NaT)
    e2 = (df["Timestamp"] != "") & df["time"].isna()
    df.loc[e2, "error_type"] = "E2_truncated_format"
    df.loc[e2, "detail"] = "διαβάζεται ως " + df.loc[e2, "time_naive"].dt.strftime("%H:%M")

    # E4: η "ημέρα του case" είναι η συχνότερη ημερομηνία του. Όποιο event πέφτει αλλού είναι λάθος.
    ok = df["error_type"] == ""
    day = df["time"].dt.normalize()
    case_day = df["CaseID"].map(day[ok].groupby(df.loc[ok, "CaseID"]).agg(lambda s: s.mode().iloc[0]))
    for i in df.index[ok & (day != case_day)]:
        days = (day[i] - case_day[i]).days
        df.at[i, "error_type"] = "E4_extreme_outlier"
        df.at[i, "detail"] = f"{days:+d} ημέρες από την ημέρα του case ({case_day[i]:%Y-%m-%d})"

    # E3: με τη σειρά του αρχείου, ο χρόνος δεν πρέπει να πηγαίνει πίσω
    for case, rows in df.groupby("CaseID"):
        last = None                                    # το τελευταίο ΣΩΣΤΟ event του case
        for i in rows.index:
            if df.at[i, "error_type"]:
                continue
            if last is not None and df.at[i, "time"] < df.at[last, "time"]:
                minutes = (df.at[last, "time"] - df.at[i, "time"]).total_seconds() / 60
                df.at[i, "error_type"] = "E3_negative_duration"
                df.at[i, "detail"] = f"{minutes:.0f} λεπτά πριν από το '{df.at[last, 'Activity']}'"
            else:
                last = i                               # στο λάθος event το last ΔΕΝ αλλάζει

    # E5: ταξινομημένα κατά χρόνο, τα σωστά events του case πρέπει να ακολουθούν την κανονική σειρά.
    #     Αν δύο διαδοχικά είναι ανάποδα, τα timestamps τους είναι ανεστραμμένα: λάθος και στα δύο.
    rank = {a: k for k, a in enumerate(standard_order(df))}
    for case, rows in df[df["error_type"] == ""].groupby("CaseID"):
        idx = list(rows.sort_values(["time", "row"]).index)
        for a, b in zip(idx, idx[1:]):
            act_a, act_b = df.at[a, "Activity"], df.at[b, "Activity"]
            if act_a in rank and act_b in rank and rank[act_a] > rank[act_b]:
                minutes = (df.at[b, "time"] - df.at[a, "time"]).total_seconds() / 60
                for i in (a, b):
                    df.at[i, "error_type"] = "E5_activity_order"
                    df.at[i, "detail"] = (f"'{act_a}' {minutes:.0f} λεπτά πριν από το '{act_b}' "
                                          f"(κανονική σειρά: {act_b} -> {act_a})")

    df["explanation"] = df["error_type"].map(EXPLAIN).fillna("")
    return df


def activity_checks(df):
    """Έλεγχοι της στήλης Activity: άγνωστα ονόματα, βήματα που λείπουν, διπλά βήματα στο ίδιο case."""
    standard = standard_order(df)
    unknown = df[~df["Activity"].isin(standard)]
    missing = {case: [a for a in standard if a not in set(g)] for case, g in df.groupby("CaseID")["Activity"]}
    missing = {case: m for case, m in missing.items() if m}
    duplicate = df[df.duplicated(["CaseID", "Activity"], keep=False)]
    rows = [
        ("Κανονική σειρά (συχνότερο variant)", "", " -> ".join(standard)),
        ("Άγνωστο όνομα δραστηριότητας", len(unknown), ", ".join(dict.fromkeys(unknown["CaseID"]))),
        ("Βήμα που λείπει", sum(len(m) for m in missing.values()),
         ", ".join(f"{c} ({', '.join(m)})" for c, m in missing.items())),
        ("Διπλό βήμα στο ίδιο case", len(duplicate), ", ".join(dict.fromkeys(duplicate["CaseID"]))),
    ]
    return pd.DataFrame(rows, columns=["check", "events", "cases"])


# ----------------------------------------------------------------------------
# 3. Τι "βλέπει" το PM4PY αν διαβάσει το log χωρίς έλεγχο
# ----------------------------------------------------------------------------
def compare_variants(df):
    import pm4py
    pm = df[["CaseID", "Activity", "time_naive"]].dropna()           # το PM4PY πετάει τα κενά
    pm = pm4py.format_dataframe(pm, case_id="CaseID", activity_key="Activity", timestamp_key="time_naive")
    seen = pd.Series({" -> ".join(v): n for v, n in pm4py.get_variants(pm).items()})
    in_file = df.groupby("CaseID")["Activity"].apply(" -> ".join).value_counts()
    table = pd.DataFrame({"in_file": in_file, "pm4py_sees": seen}).fillna(0).astype(int)
    return table.sort_values("pm4py_sees", ascending=False).rename_axis("variant")


def compare_with_xes(df):
    """Έχει το XES τα ίδια timestamps με το CSV;"""
    xes = []
    for trace in ET.parse(ROOT / "data" / "insurance_claims_log.xes").getroot().iter("trace"):
        for event in trace.iter("event"):
            values = {a.get("key"): a.get("value") for a in event}
            xes.append(values.get("time:timestamp", ""))
    csv = list(df.sort_values(["case_num", "row"])["Timestamp"])
    differences = sum(a != b for a, b in zip(csv, xes))
    return f"CSV: {len(csv)} events, XES: {len(xes)} events, διαφορές στα timestamps: {differences}"


# ----------------------------------------------------------------------------
# 4. Dotted chart
# ----------------------------------------------------------------------------
# Χρώματα με ΔΙΑΦΟΡΕΤΙΚΗ φωτεινότητα + διαφορετικό σχήμα, ώστε να ξεχωρίζουν και χωρίς χρώμα
STYLE = {"Register Claim": ("#000000", "o"), "Verify Documents": ("#0072B2", "s"),
         "Evaluate Claim": ("#D55E00", "^"), "Approve Claim": ("#56B4E9", "D"), "Close Claim": ("#F0E442", "P")}


def dotted_chart(df, title, path):
    fig, ax = plt.subplots(figsize=(10, 15))
    d = df[df["time_naive"].notna()]
    hour = d["time_naive"].dt.hour + d["time_naive"].dt.minute / 60
    for activity in STYLE:                                  # το Activity εδώ μόνο για τα χρώματα
        m = d["Activity"] == activity
        color, marker = STYLE[activity]
        ax.scatter(hour[m], d.loc[m, "case_num"], c=color, marker=marker, s=26,
                   edgecolors="#333333", linewidths=0.4, label=activity, zorder=3)
    bad = d[d["error_type"] != ""]
    bad_hour = bad["time_naive"].dt.hour + bad["time_naive"].dt.minute / 60
    ax.scatter(bad_hour, bad["case_num"], s=170, facecolors="none", edgecolors="#C00000",
               linewidths=2.2, label="Λάθος timestamp (E2–E5)", zorder=4)
    for x, (_, r) in zip(bad_hour, bad.iterrows()):
        ax.annotate(f"{r['CaseID']} {r['error_type'][:2]}", (x, r["case_num"]), xytext=(7, -3),
                    textcoords="offset points", fontsize=7, fontweight="bold", color="#C00000")
    missing = df[df["error_type"] == "E1_missing"]
    ax.scatter([hour.min() - 0.6] * len(missing), missing["case_num"], marker="X", s=110, c="#C00000",
               label="Κενό timestamp (E1)", zorder=4)
    ax.invert_yaxis()
    ax.set_xlabel("Ώρα της ημέρας")
    ax.set_ylabel("Case #")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 5. Εκτέλεση
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    for name, path in LOGS.items():
        out = Path(__file__).resolve().parent / "results" / name
        out.mkdir(parents=True, exist_ok=True)

        df = find_errors(load_log(path))
        errors = df[df["error_type"] != ""]
        errors[["row", "CaseID", "Activity", "Timestamp", "error_type", "explanation", "detail"]].to_csv(
            out / "errors.csv", index=False, encoding="utf-8-sig")
        summary = errors.groupby("error_type").agg(
            events=("row", "count"), cases=("CaseID", lambda s: ", ".join(dict.fromkeys(s))))
        summary.to_csv(out / "summary.csv", encoding="utf-8-sig")
        checks = activity_checks(df)
        checks.to_csv(out / "activity_checks.csv", index=False, encoding="utf-8-sig")
        variants = compare_variants(df)
        variants.to_csv(out / "variants.csv", encoding="utf-8-sig")
        dotted_chart(df, f"Dotted chart — λάθη στα timestamps ({name})", out / "dotted_chart.png")

        print(f"\n===== {name}: {len(df)} events, {df['CaseID'].nunique()} cases, {len(errors)} λάθη =====")
        print(summary.to_string())
        print("\nΈλεγχοι Activity:")
        print(checks.to_string(index=False))
        print("\nVariants (αρχείο / PM4PY):")
        print(variants.to_string())
        if name == "original":
            check = compare_with_xes(df)
            (out / "xes_check.txt").write_text(check + "\n", encoding="utf-8")
            print("\n" + check)
        print(f"Αποτελέσματα στο: {out.relative_to(ROOT)}")
