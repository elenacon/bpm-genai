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
- **repaired:** μετά τη διόρθωση των 15 λαθών timestamp του Ερ. 1 (E1, E2, E3) με το Ερ. 5 (Λύση Α, στατιστική).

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
| repaired | Heuristic | 0.991 | 1.000 | 93% | Ναι | 0 |
| repaired | Inductive | 1.000 | 1.000 | 100% | Ναι | 0 |

Variants: 5 στο raw, 2 στο repaired (όσα έχει και το ίδιο το αρχείο).

## Σχολιασμός

**α-miner: ο πιο ευαίσθητος στα λάθη.**

- Υπάρχει trace που ξεκινά από Verify (κενό Register στο Case_77) και trace Register → Evaluate (κενό Verify στο Case_28).
- Γι' αυτό φτιάχνει επιπλέον places και το δίκτυο βγαίνει **μη sound**: κανένα trace δεν «παίζεται» χωρίς λάθος (0%).
- Επειδή εμφανίζονται και οι δύο σειρές Evaluate/Approve (λόγω των E3 και των 7 cases με Approve πριν από Evaluate), τα θεωρεί **παράλληλα**. Είναι τυπικό αποτέλεσμα λανθασμένης σειράς events (Dixit κ.ά., 2018).

**Heuristic miner: πιο ανθεκτικός.**

- Μετρά συχνότητες και αγνοεί τις σπάνιες σχέσεις. Προσθέτει μόνο ένα silent transition (για παράλειψη του Register) και έχει fitness 0.977.
- Παρ' όλα αυτά «μαθαίνει» δύο δρόμους προς το Approve, εξαιτίας των E3 και των 7 cases με Approve πριν από Evaluate.

**Inductive miner: sound, αλλά υπεργενικεύει.**

- Εγγυάται sound μοντέλο και fitness 1.0.
- Το πετυχαίνει με 4 silent transitions που επιτρέπουν παράλειψη των Register, Verify και Evaluate. Γι' αυτό η precision πέφτει στο **0.729**: το μοντέλο επιτρέπει, π.χ., κλείσιμο απαίτησης χωρίς αξιολόγηση.

**Μετά τη διόρθωση των timestamps:**

- Τα κενά (E1) συμπληρώνονται, άρα **χάνονται όλα τα silent transitions** και τα traces που ξεκινούσαν από Verify ή παρέλειπαν βήματα. Τα variants πέφτουν από 5 σε 2.
- Το α-miner γίνεται **sound** με fitness = precision = 1 (από 0% σε 100% τέλεια traces).
- Μένουν όμως τα 7 cases όπου το Approve έχει έγκυρο timestamp πριν από το Evaluate. Αυτά δεν είναι λάθος timestamp, άρα δεν διορθώνονται:
  - **α-miner και Inductive:** δείχνουν **Evaluate ∥ Approve** (παράλληλα μετά το Verify, συγχρονισμός στο Close). Χωράνε όλο το log (fitness 1.0), με κόστος ότι επιτρέπουν και τις δύο σειρές.
  - **Heuristic:** κρατά τη συχνότερη σειρά Evaluate → Approve και θεωρεί τα 7 cases θόρυβο. Γι' αυτό fitness 0.991 και 93% τέλεια traces (93 = τα cases του κανονικού variant).
- Άρα τα λάθη στα timestamps εξηγούν τα silent transitions, το μη sound α-miner και την πτώση της precision. Η παραλληλία Evaluate/Approve δεν οφείλεται σε λάθος timestamp, αλλά στη **συμπεριφορά** που καταγράφεται στο log.

**Συνθετικό log** (έχει και λάθη ημέρας E4): στο raw ο α-miner πέφτει σε fitness **0.757** και ο Heuristic βγαίνει **μη sound** (4 silent transitions). Μετά τη διόρθωση: α-miner και Inductive fitness = precision = 1 με Evaluate ∥ Approve (λόγω των 4 cases με ανταλλαγμένη σειρά, που δεν εντοπίζονται χωρίς έλεγχο του Activity), Heuristic fitness 0.993 με 96% τέλεια traces.
