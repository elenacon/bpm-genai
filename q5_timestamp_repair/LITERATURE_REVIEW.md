# Ερώτημα 5 — Σύντομη βιβλιογραφική ανασκόπηση

> Έτοιμο κείμενο για την αναφορά (~1 σελίδα). Πριν την υποβολή **ελέγξτε κάθε παραπομπή** (τίτλο, έτος, σελίδες) στο Google Scholar ή στο DOI, και προσαρμόστε το ύφος στο δικό σας.

## 5.1 Το πρόβλημα: ατέλειες στα timestamps των event logs

Η ποιότητα των δεδομένων είναι προϋπόθεση για αξιόπιστο process mining. Οι Bose, Mans και van der Aalst (2013) κατατάσσουν τα προβλήματα ποιότητας των event logs σε κατηγορίες (ελλείπουσες, λανθασμένες, ανακριβείς και άσχετες τιμές) και επισημαίνουν ότι **τα timestamps είναι το πιο ευάλωτο χαρακτηριστικό**, επειδή καθορίζουν τη σειρά των events και επομένως το μοντέλο που ανακαλύπτεται. Οι Suriadi κ.ά. (2017) περιγράφουν επαναλαμβανόμενα «μοτίβα ατελειών» (π.χ. *form-based event capture*, *unanchored event*, *inadvertent time travel*). Το τελευταίο αντιστοιχεί ακριβώς στα σφάλματα E3 και E4 του log μας: ένα event εμφανίζεται να συνέβη πριν από το προηγούμενό του ή σε λάθος ημέρα. Οι Dixit κ.ά. (2018) δείχνουν ότι **λάθη στη σειρά των events** οδηγούν σε μοντέλα με ψευδή παραλληλία και προτείνουν εντοπισμό και διόρθωση με βάση τη σειρά της διαδικασίας. Αυτό ακολουθούμε και εμείς. Η κανονική σειρά βγαίνει από τα δεδομένα, ως το συχνότερο variant. Όταν οι χρόνοι δύο βημάτων τα βάζουν σε σειρά που δεν υπάρχει στη διαδικασία (π.χ. Approve πριν από Evaluate), τα δύο timestamps θεωρούνται ανεστραμμένα (E5) και ανταλλάσσονται. Έτσι χάνεται η ψευδής παραλληλία στα μοντέλα του Ερ. 2.

## 5.2 Λύση Α — Στατιστική επεξεργασία

Η στατιστική προσέγγιση βασίζεται σε δύο ιδέες: **ανθεκτικές (robust) εκτιμήσεις** και **χρονικούς περιορισμούς**.

- **Εντοπισμός:** Η διάμεσος και το ενδοτεταρτημοριακό εύρος (IQR) επηρεάζονται ελάχιστα από ακραίες τιμές, σε αντίθεση με τον μέσο όρο και την τυπική απόκλιση. Γι' αυτό είναι η τυπική επιλογή για εντοπισμό outliers σε μικρά δείγματα.
- **Διόρθωση:** Οι Song, Cao και Wang (2016) διατυπώνουν τη διόρθωση timestamps ως πρόβλημα ικανοποίησης **χρονικών περιορισμών**: ένα timestamp πρέπει να βρίσκεται μεταξύ των γειτονικών events και να σέβεται τις τυπικές διάρκειες. Παρόμοια, οι Rogge-Solti κ.ά. (2013) επιδιορθώνουν ελλείποντα events και timestamps με στοχαστικά χρονικά μοντέλα της διαδικασίας.
- **Η δική μας υλοποίηση:** Είναι η απλούστερη μορφή αυτών των ιδεών. Το λανθασμένο timestamp εκτιμάται με **παρεμβολή (interpolation)** ανάμεσα στο προηγούμενο και στο επόμενο σωστό event του ίδιου case, με βάρη τις **διάμεσες διάρκειες** των βημάτων. Η μέθοδος είναι ουσιαστικά *single imputation* υπό την υπόθεση ότι τα δεδομένα λείπουν τυχαία (MAR) (Little & Rubin, 2019).

**Γιατί την επιλέξαμε:** Είναι διαφανής και ερμηνεύσιμη, δεν χρειάζεται εκπαίδευση και δουλεύει με πολύ λίγα δεδομένα (100 cases). Επιπλέον αποτελεί ισχυρό σημείο αναφοράς (baseline) για κάθε πιο σύνθετη μέθοδο.

## 5.3 Λύση Β — Πρόβλεψη με Machine Learning

Η πρόβλεψη χρόνων στις επιχειρησιακές διαδικασίες είναι ώριμο πεδίο: το *predictive process monitoring*. Οι Tax κ.ά. (2017) χρησιμοποιούν LSTM για να προβλέψουν την επόμενη δραστηριότητα και τον χρόνο της. Για πινακοποιημένα δεδομένα μικρού μεγέθους, όμως, τα **Random Forests** (Breiman, 2001) είναι συνήθως προτιμότερα, για τέσσερις λόγους:

- χειρίζονται μη γραμμικές σχέσεις και αλληλεπιδράσεις, π.χ. χρήστης × δραστηριότητα,
- χρειάζονται ελάχιστη ρύθμιση,
- δεν υπερπροσαρμόζονται εύκολα, χάρη στο bagging,
- δίνουν μέτρο σημαντικότητας χαρακτηριστικών (feature importance), άρα είναι ερμηνεύσιμα.

Το MissForest (Stekhoven & Bühlmann, 2012) έχει δείξει ότι τα Random Forests αποδίδουν πολύ καλά ως μέθοδος **imputation** σε μικτά δεδομένα (κατηγορικά + αριθμητικά).

**Η δική μας υλοποίηση:** Το μοντέλο εκπαιδεύεται στα σωστά events και προβλέπει τη **διάρκεια κάθε βήματος** από τη δραστηριότητα, τον χρήστη, το κόστος και τον προηγούμενο χρήστη και κόστος. Το λανθασμένο timestamp ανακατασκευάζεται από τους σωστούς γείτονές του και τις προβλεπόμενες διάρκειες.

**Γιατί την επιλέξαμε:** Αν η διάρκεια εξαρτάται από τα χαρακτηριστικά του event (π.χ. οι ακριβότερες απαιτήσεις αξιολογούνται πιο αργά), το ML αξιοποιεί αυτή την πληροφορία, ενώ η διάμεσος την αγνοεί.

## 5.4 Ο ρόλος των LLMs

Τα LLMs έχουν αξιόλογη ικανότητα παραγωγής κώδικα (Chen κ.ά., 2021) αλλά και γνωστή τάση για **hallucinations**, δηλαδή περιεχόμενο που δεν στηρίζεται στην είσοδο (Ji κ.ά., 2023). Για τη χρήση LLMs στο process mining, οι Berti, Schuster και van der Aalst (2023) προτείνουν να δίνονται στο μοντέλο **αφαιρέσεις (abstractions)** του log αντί για τα ακατέργαστα δεδομένα.

Ακολουθώντας αυτή τη λογική, στην υλοποίησή μας τα LLMs **δεν παράγουν απευθείας timestamps**. Παράγουν **κώδικα** που εφαρμόζει τη ζητούμενη μέθοδο. Ο κώδικας εκτελείται πάνω στα πραγματικά δεδομένα και αξιολογείται αντικειμενικά (Ερώτημα 6).

## Βιβλιογραφία (IEEE style — επιβεβαιώστε πριν την υποβολή)

1. R. P. J. C. Bose, R. S. Mans, W. M. P. van der Aalst, "Wanna improve process mining results?," *IEEE Symp. Computational Intelligence and Data Mining (CIDM)*, 2013, pp. 127–134.
2. S. Suriadi, R. Andrews, A. H. M. ter Hofstede, M. T. Wynn, "Event log imperfection patterns for process mining: Towards a systematic approach to cleaning event logs," *Information Systems*, vol. 64, pp. 132–150, 2017.
3. P. M. Dixit et al., "Detection and interactive repair of event ordering imperfection in process logs," *CAiSE 2018*, LNCS 10816, Springer, pp. 274–290.
4. S. Song, Y. Cao, J. Wang, "Cleaning timestamps with temporal constraints," *Proc. VLDB Endowment*, vol. 9, no. 10, pp. 708–719, 2016.
5. A. Rogge-Solti, R. S. Mans, W. M. P. van der Aalst, M. Weske, "Improving documentation by repairing event logs," *PoEM 2013*, LNBIP 165, Springer, pp. 129–144.
6. R. J. A. Little, D. B. Rubin, *Statistical Analysis with Missing Data*, 3rd ed., Wiley, 2019.
7. N. Tax, I. Verenich, M. La Rosa, M. Dumas, "Predictive business process monitoring with LSTM neural networks," *CAiSE 2017*, LNCS 10253, Springer, pp. 477–492.
8. L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
9. D. J. Stekhoven, P. Bühlmann, "MissForest—non-parametric missing value imputation for mixed-type data," *Bioinformatics*, vol. 28, no. 1, pp. 112–118, 2012.
10. M. Chen et al., "Evaluating large language models trained on code," arXiv:2107.03374, 2021.
11. Z. Ji et al., "Survey of hallucination in natural language generation," *ACM Computing Surveys*, vol. 55, no. 12, 2023.
12. A. Berti, D. Schuster, W. M. P. van der Aalst, "Abstractions, scenarios, and prompt definitions for process mining with LLMs: A case study," *BPM 2023 Workshops*, arXiv:2307.02194.
13. W. M. P. van der Aalst, *Process Mining: Data Science in Action*, 2nd ed., Springer, 2016.
14. A. Berti, S. J. van Zelst, W. M. P. van der Aalst, "Process Mining for Python (PM4Py): Bridging the gap between process- and data science," *ICPM Demo Track*, arXiv:1905.06169, 2019.
15. W. M. P. van der Aalst, A. J. M. M. Weijters, L. Maruster, "Workflow mining: Discovering process models from event logs," *IEEE Trans. Knowledge and Data Engineering*, vol. 16, no. 9, pp. 1128–1142, 2004. *(α-miner)*
16. A. J. M. M. Weijters, W. M. P. van der Aalst, "Rediscovering workflow models from event-based data using Little Thumb," *Integrated Computer-Aided Engineering*, vol. 10, no. 2, pp. 151–162, 2003. *(heuristic miner)*
17. S. J. J. Leemans, D. Fahland, W. M. P. van der Aalst, "Discovering block-structured process models from event logs — a constructive approach," *PETRI NETS 2013*, LNCS 7927, Springer, pp. 311–329. *(inductive miner)*
18. J. Muñoz-Gama, J. Carmona, "A fresh look at precision in process conformance," *BPM 2010*, LNCS 6336, Springer, pp. 211–226. *(ETConformance precision)*
