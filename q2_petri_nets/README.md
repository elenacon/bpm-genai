# Ερώτημα 2 — Petri nets με α-, heuristic και inductive miner

> *«Με βάση και πάλι κάποιο προγραμματιστικό εργαλείο (πχ. βιβλιοθήκη PM4PY της Python), χρησιμοποιήστε τους αλγορίθμους α-miner, heuristic miner, inductive miner για να παράξετε το Petri-Net μοντέλο της διαδικασίας και αναλύστε τις διαφορές που παρατηρείτε. Σχολιάστε το κάθε μοντέλο λαμβάνοντας υπόψιν τα λάθη στα timestamps.»*

## Αρχεία

| Αρχείο | Τι κάνει |
|---|---|
| `discover_models.py` | Τρέχει τους 3 αλγορίθμους σε 2 εκδοχές του log, αποθηκεύει Petri nets και μετρικές |
| `page.py` | Η σελίδα «Ερ. 2» της εφαρμογής |
| `results/<log>/` | `petri_<αλγόριθμος>_<εκδοχή>.png` (6 εικόνες) και `metrics.csv` |

Εκτέλεση: `python q2_petri_nets/discover_models.py`. Χρειάζεται πρώτα τα αποτελέσματα των Ερ. 1 και 5 και εγκατεστημένο το **Graphviz** για τις εικόνες.

## Μέθοδος

Κάθε αλγόριθμος τρέχει σε δύο εκδοχές του log, για να φανεί πώς επηρεάζουν τα λάθη το μοντέλο:

- **raw:** όπως θα το διάβαζε το PM4PY, με τα λάθη,
- **repaired:** μετά τη διόρθωση των 29 λαθών timestamp του Ερ. 1 (E1, E2, E3, E5) με το Ερ. 5 (Λύση Α, στατιστική).

**Ορισμοί:**

- **Fitness:** πόσο καλά «χωράει» το log στο μοντέλο.
- **Precision:** αν το μοντέλο επιτρέπει συμπεριφορά που δεν υπάρχει στο log.
- **Sound:** κάθε case μπορεί να ολοκληρωθεί σωστά, χωρίς αδιέξοδα.
- **Silent transition:** «αόρατο» βήμα που επιτρέπει παράλειψη δραστηριοτήτων.

## Αποτελέσματα (αρχικό log)

| Log | Αλγόριθμος | Fitness | Precision | Τέλεια traces | Sound | Silent transitions |
|---|---|---|---|---|---|---|
| raw | α-miner | 0.937 | 1.000 | 0% | **Όχι** | 0 |
| raw | Heuristic | 0.977 | 1.000 | 84% | Ναι | 1 |
| raw | Inductive | **1.000** | **0.729** | 100% | Ναι | 4 |
| repaired | α-miner | 1.000 | 1.000 | 100% | Ναι | 0 |
| repaired | Heuristic | 1.000 | 1.000 | 100% | Ναι | 0 |
| repaired | Inductive | 1.000 | 1.000 | 100% | Ναι | 0 |

Variants: 5 στο raw, **1** στο repaired. Και τα 100 cases ακολουθούν Register → Verify → Evaluate → Approve → Close.

## Σχολιασμός

**α-miner: ο πιο ευαίσθητος στα λάθη.**

- Υπάρχει trace που ξεκινά από Verify (κενό Register στο Case_77) και trace Register → Evaluate (κενό Verify στο Case_28).
- Γι' αυτό φτιάχνει επιπλέον places και το δίκτυο βγαίνει **μη sound**: κανένα trace δεν «παίζεται» χωρίς λάθος (0%).
- Επειδή εμφανίζονται και οι δύο σειρές Evaluate/Approve (λόγω των E3 και των 7 cases με ανεστραμμένα timestamps, E5), τα θεωρεί **παράλληλα**. Είναι τυπικό αποτέλεσμα λανθασμένης σειράς events (Dixit κ.ά., 2018).

**Heuristic miner: πιο ανθεκτικός.**

- Μετρά συχνότητες και αγνοεί τις σπάνιες σχέσεις. Προσθέτει μόνο ένα silent transition (για παράλειψη του Register) και έχει fitness 0.977.
- Παρ' όλα αυτά «μαθαίνει» δύο δρόμους προς το Approve, εξαιτίας των E3 και των 7 cases με E5.

**Inductive miner: sound, αλλά υπεργενικεύει.**

- Εγγυάται sound μοντέλο και fitness 1.0.
- Το πετυχαίνει με 4 silent transitions που επιτρέπουν παράλειψη των Register, Verify και Evaluate. Γι' αυτό η precision πέφτει στο **0.729**: το μοντέλο επιτρέπει, π.χ., κλείσιμο απαίτησης χωρίς αξιολόγηση.

**Μετά τη διόρθωση των timestamps:**

- Τα κενά (E1) συμπληρώνονται, άρα **χάνονται όλα τα silent transitions** και τα traces που ξεκινούσαν από Verify ή παρέλειπαν βήματα.
- Τα E3 και E5 διορθώνονται, άρα το Approve έρχεται πάντα μετά το Evaluate. Τα variants πέφτουν από 5 σε **1**.
- Και οι **τρεις** αλγόριθμοι βρίσκουν τότε το **ίδιο** sequential Petri net: Register → Verify → Evaluate → Approve → Close, με 6 places, 5 transitions, fitness = precision = 1 και 100% τέλεια traces.
- Άρα **όλες** οι διαφορές των τριών μοντέλων στο raw οφείλονται στα λάθη των timestamps:
  - τα κενά και οι ελλιπείς τιμές δίνουν silent transitions, μη sound α-miner και χαμηλή precision στο Inductive,
  - οι αρνητικές διάρκειες και τα ανεστραμμένα timestamps δίνουν την ψεύτικη παραλληλία Evaluate ∥ Approve.
- Χωρίς τον έλεγχο της σειράς (E5) τα 7 cases θα έμεναν. Τότε το α-miner και το Inductive θα έδειχναν Evaluate ∥ Approve, και το Heuristic θα είχε fitness 0.991 με 93% τέλεια traces.

**Συνθετικό log** (έχει και λάθη ημέρας E4): στο raw ο α-miner πέφτει σε fitness **0.757** και ο Heuristic βγαίνει **μη sound** (4 silent transitions). Μετά τη διόρθωση, και οι τρεις αλγόριθμοι δίνουν το ίδιο sequential μοντέλο με fitness = precision = 1. Οι 4 ανταλλαγές Evaluate ↔ Approve εντοπίζονται πια (E5) και διορθώνονται.
