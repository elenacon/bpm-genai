"""
Συνθετικό log με ΓΝΩΣΤΑ λάθη στα timestamps (χρειάζεται για τα Ερωτήματα 5 και 6).

Γιατί: στο αρχικό log δεν ξέρουμε ποια είναι η ΣΩΣΤΗ τιμή ενός λανθασμένου timestamp.
Εδώ την ξέρουμε (ground truth), άρα μπορούμε να μετρήσουμε πραγματικό Accuracy.

Ίδια δομή με το αρχικό: 100 cases, 5 βήματα, User_A..User_E, Cost 50–500, ένα case ανά ημέρα.
Σκόπιμη διαφορά (δηλώνεται στην αναφορά): εδώ η διάρκεια κάθε βήματος εξαρτάται από
τον χρήστη και το κόστος, ώστε ένα μοντέλο Machine Learning να έχει κάτι να μάθει.

Εκτέλεση (από τον κεντρικό φάκελο):   python data/make_synthetic_log.py
Παράγει:  data/synthetic_log.csv    (το log με τα λάθη)
          data/synthetic_truth.csv  (η σωστή τιμή και ο τύπος λάθους κάθε event)
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ORDER = ["Register Claim", "Verify Documents", "Evaluate Claim", "Approve Claim", "Close Claim"]
USER_SPEED = {"User_A": 0.85, "User_B": 1.00, "User_C": 1.15, "User_D": 0.95, "User_E": 1.25}
BASE_MIN = {"Verify Documents": 50, "Evaluate Claim": 55, "Approve Claim": 45, "Close Claim": 40}
COST_EFFECT = {"Verify Documents": 0.04, "Evaluate Claim": 0.12, "Approve Claim": 0.05, "Close Claim": 0.03}
ERRORS = [("missing", 5), ("truncated", 5), ("negative", 5), ("outlier", 4), ("swapped", 4)]   # τύπος, πλήθος cases

rng = np.random.default_rng(7)          # σταθερό seed -> κάθε φορά τα ίδια δεδομένα


def fmt(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S")


# 1. Καθαρό log -----------------------------------------------------------------
rows = []
for n in range(1, 101):
    t = pd.Timestamp("2026-09-01") + pd.Timedelta(days=n - 1)
    t += pd.Timedelta(minutes=int(rng.integers(9 * 60 + 30, 13 * 60 + 1)))      # Register μεταξύ 09:30 και 13:00
    for i, activity in enumerate(ORDER):
        user = rng.choice(list(USER_SPEED))
        cost = int(rng.integers(50, 501))
        if i > 0:
            minutes = BASE_MIN[activity] * USER_SPEED[user] + COST_EFFECT[activity] * cost + rng.normal(0, 8)
            t += pd.Timedelta(minutes=int(round(np.clip(minutes, 25, 180))))
        rows.append({"CaseID": f"Case_{n}", "Activity": activity, "true": t, "User": user, "Cost": cost})
log = pd.DataFrame(rows)
log["Timestamp"] = log["true"].map(fmt)
log["error_type"] = "none"

# 2. Εισαγωγή λαθών: κάθε επιλεγμένο case παίρνει ΕΝΑΝ τύπο λάθους --------------
cases = list(rng.permutation(log["CaseID"].unique()))
swapped = []
for error_type, count in ERRORS:
    chosen, cases = cases[:count], cases[count:]
    for k, case in enumerate(chosen):
        idx = log.index[log["CaseID"] == case]
        if error_type == "missing":                       # κενή τιμή
            j = rng.choice(idx)
            log.loc[j, ["Timestamp", "error_type"]] = ["", error_type]
        elif error_type == "truncated":                   # χάνονται τα λεπτά: '2026-09-13T16'
            j = rng.choice([i for i in idx if log.at[i, "true"].minute != 0])
            log.loc[j, ["Timestamp", "error_type"]] = [log.at[j, "true"].strftime("%Y-%m-%dT%H"), error_type]
        elif error_type == "negative":                    # πριν από το προηγούμενο event
            j = rng.choice(idx[2:])
            bad = log.at[j - 1, "true"] - pd.Timedelta(minutes=int(rng.integers(5, 31)))
            log.loc[j, ["Timestamp", "error_type"]] = [fmt(bad), error_type]
        elif error_type == "outlier":                     # +2..5 ημέρες, ή λάθος έτος στο τελευταίο
            j = rng.choice(idx[1:])
            if k == count - 1:
                bad = log.at[j, "true"].replace(year=2062)
            else:
                bad = log.at[j, "true"] + pd.Timedelta(days=int(rng.integers(2, 6)))
            log.loc[j, ["Timestamp", "error_type"]] = [fmt(bad), error_type]
        elif error_type == "swapped":                     # ανταλλαγή Evaluate <-> Approve
            e, a = idx[2], idx[3]
            te, ta = log.at[e, "Timestamp"], log.at[a, "Timestamp"]
            log.loc[e, ["Timestamp", "error_type"]] = [ta, error_type]
            log.loc[a, ["Timestamp", "error_type"]] = [te, error_type]
            swapped.append(case)

# 3. Στα swapped cases οι γραμμές μπαίνουν με χρονολογική σειρά (όπως στο αρχικό log) --
log["order"] = log.groupby("CaseID").cumcount()
for case in swapped:
    m = log["CaseID"] == case
    log.loc[m, "order"] = pd.to_datetime(log.loc[m, "Timestamp"]).rank(method="first") - 1
log["n"] = log["CaseID"].str[5:].astype(int)
log = log.sort_values(["n", "order"])

# 4. Αποθήκευση -------------------------------------------------------------------
log[["CaseID", "Activity", "Timestamp", "User", "Cost"]].to_csv(HERE / "synthetic_log.csv", index=False)
truth = log[["CaseID", "Activity", "Timestamp", "true", "error_type"]].rename(
    columns={"Timestamp": "dirty_timestamp", "true": "true_timestamp"})
truth["true_timestamp"] = truth["true_timestamp"].map(fmt)
truth.to_csv(HERE / "synthetic_truth.csv", index=False)

print("Γράφτηκαν: data/synthetic_log.csv και data/synthetic_truth.csv")
bad = truth[truth["error_type"] != "none"]
print(bad.groupby("error_type")["CaseID"].agg(events="count", cases=lambda s: ", ".join(dict.fromkeys(s))))
