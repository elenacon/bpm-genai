# Εργασία ΒΡΜ-GenAI — ΜΗΥΠ 521

Process Mining και Generative AI σε ένα event log ασφαλιστικών απαιτήσεων (100 cases, 500 events).

**Online σύστημα (Ερωτήματα 3, 4, 5):** https://<όνομα-app>.streamlit.app  ← *βάλτε εδώ το link μετά το deploy*

---

## 1. Ένας φάκελος για κάθε ερώτημα

Κάθε φάκελος είναι **ανεξάρτητος**: έχει τον δικό του κώδικα, το δικό του `README.md` (τι ζητά το ερώτημα, πώς λύθηκε, τα αποτελέσματα) και τον δικό του φάκελο `results/`. Οι φάκελοι επικοινωνούν κυρίως μέσα από τα **αρχεία αποτελεσμάτων** (π.χ. το Ερ. 5 διαβάζει ποια events είναι λάθος από το `q1_errors/results/`). Μία εξαίρεση: ο βοηθός του Ερ. 3 χρησιμοποιεί τις συναρτήσεις του Ερ. 4 (`q4_trace_summary/trace_summary.py`) για αιτήματα όπως «Summarize Case_60», όπως ζητά η εκφώνηση («χρησιμοποιώντας και πάλι το σύστημα του ερωτήματος 3»).

```
bpm_genai/
├── app.py                     η εφαρμογή: ενώνει τις σελίδες των ερωτημάτων + πλαϊνή στήλη (τα δύο LLMs)
├── data/                      τα δεδομένα
│   ├── insurance_claims_log.csv / .xes   το log της εκφώνησης
│   ├── make_synthetic_log.py             φτιάχνει το συνθετικό log με γνωστά λάθη
│   └── synthetic_log.csv, synthetic_truth.csv
│
├── q1_errors/                 Ερ. 1  λάθη στα timestamps και στη σειρά των βημάτων (pandas + PM4PY, χωρίς LLM)
│   ├── find_errors.py  page.py  README.md  results/
├── q2_petri_nets/             Ερ. 2  Petri nets με α-, heuristic, inductive miner
│   ├── discover_models.py  page.py  README.md  results/
├── q3_assistant/              Ερ. 3  ψηφιακός βοηθός (LLM)
│   ├── assistant.py  page.py  README.md
├── q4_trace_summary/          Ερ. 4  περίληψη trace με enhancement (LLM)
│   ├── trace_summary.py  page.py  README.md
├── q5_timestamp_repair/       Ερ. 5  διόρθωση: 2 LLMs × 2 λύσεις (+ οι λύσεις χωρίς LLM)
│   ├── repair_without_llm.py  repair_with_llm.py  page.py  README.md  LITERATURE_REVIEW.md  results/
├── q6_quality_tables/         Ερ. 6  πίνακες 2×2 ποιότητας
│   ├── make_tables.py  page.py  README.md  results/
├── q7_time_cost/              Ερ. 7  χρόνος και κόστος
│   ├── make_tables.py  page.py  README.md  results/
│
├── requirements.txt           βιβλιοθήκες της εφαρμογής (αυτό διαβάζει το Streamlit Cloud)
├── requirements-local.txt     + pm4py, matplotlib για τα Ερ. 1–2 στον υπολογιστή σας
├── .gitignore                 εξαιρεί το αρχείο με το API key
└── .streamlit/secrets.toml.example
```

**Σε κάθε φάκελο:** το αρχείο `.py` με το όνομα του ερωτήματος έχει **όλη τη λογική**. Το `page.py` είναι **μόνο** η σελίδα της εφαρμογής (κουμπιά, πίνακες) και καλεί το πρώτο.

## 2. Σειρά εκτέλεσης

Όλες οι εντολές τρέχουν από τον κεντρικό φάκελο (`bpm_genai`). Τα αποτελέσματα υπάρχουν ήδη στους φακέλους `results/`, οπότε τα βήματα 1–4 χρειάζονται μόνο αν αλλάξετε κάτι.

| Βήμα | Εντολή | Τι κάνει |
|---|---|---|
| 0 | `pip install -r requirements-local.txt` | εγκατάσταση βιβλιοθηκών |
| 1 | `python data/make_synthetic_log.py` | συνθετικό log με γνωστά λάθη |
| 2 | `python q1_errors/find_errors.py` | **Ερ. 1**: βρίσκει τα λάθη |
| 3 | `python q5_timestamp_repair/repair_without_llm.py` | **Ερ. 5**: οι δύο λύσεις χωρίς LLM (τις χρειάζεται το Ερ. 2) |
| 4 | `python q2_petri_nets/discover_models.py` | **Ερ. 2**: Petri nets (θέλει Graphviz) |
| 5 | `streamlit run app.py` | **Ερ. 3, 4, 5** στην εφαρμογή (θέλει API key) |
| 6 | σελίδες 6 και 7 της εφαρμογής, ή `python q6_quality_tables/make_tables.py` και `python q7_time_cost/make_tables.py` | **Ερ. 6, 7**: πίνακες 2×2 |

Η εκφώνηση επιτρέπει το Ερ. 5 πριν από το 2. Γι' αυτό το βήμα 3 τρέχει πριν από το 4: το Ερ. 2 συγκρίνει τα μοντέλα πριν και μετά τη διόρθωση.

Για τα Ερ. 5–7 με LLM μπορείτε να τρέξετε και τους 4 συνδυασμούς από το terminal. Στο PowerShell (Μοντέλο A = GPT-4o mini, Μοντέλο B = Gemini 3.8 Flash, η προεπιλογή):

```powershell
$env:OPENAI_API_KEY = "sk-..."
$env:GEMINI_API_KEY = "..."
python q5_timestamp_repair/repair_with_llm.py --dataset synthetic --reps 3
python q6_quality_tables/make_tables.py
python q7_time_cost/make_tables.py
```

Για άλλο Μοντέλο B: `--provider-b anthropic --model-b claude-haiku-5-5` (με `$env:ANTHROPIC_API_KEY`). Σε macOS/Linux αντί για `$env:X = "..."` γράφετε `export X="..."`.

## 3. Τα δύο LLMs

**Μοντέλο A:** `gpt-4o-mini-2024-07-18` της OpenAI. **Μοντέλο B:** `gemini-3.8-flash` της Google. Η εταιρεία και το όνομα κάθε μοντέλου ορίζονται στα Secrets (`MODEL_A_PROVIDER`, `MODEL_A_NAME`, `MODEL_B_PROVIDER`, `MODEL_B_NAME`), χωρίς αλλαγή στον κώδικα. Η πλαϊνή στήλη τα δείχνει και ζητά API key μόνο αν λείπει από τα Secrets. Οι επιλογές:

| Εταιρεία | Παράδειγμα μοντέλου | $ / 1M input | $ / 1M output | Key στα Secrets |
|---|---|---|---|---|
| OpenAI | `gpt-4o-mini-2024-07-18` | 0.15 | 0.60 | `OPENAI_API_KEY` |
| OpenAI | `gpt-4o-2024-11-20` | 2.50 | 10.00 | `OPENAI_API_KEY` |
| Anthropic (Claude) | `claude-haiku-5-5` | 0.10 | 0.50 | `ANTHROPIC_API_KEY` |
| Anthropic (Claude) | `claude-sonnet-5-5` | 2.00 | 10.00 | `ANTHROPIC_API_KEY` |
| Google (Gemini) | `gemini-3.8-flash` | 0.75 (1.50 από 1/1/2027) | 3.75 (7.50 από 1/1/2027) | `GEMINI_API_KEY` |
| Άλλο (Groq, OpenRouter, …) | ό,τι δίνει η υπηρεσία | — | — | `OTHER_API_KEY` + `OTHER_BASE_URL` |

Τιμές όπως ίσχυαν τον Νοέμβριο 2026: **ελέγξτε τις ξανά** πριν την αναφορά και γράψτε ημερομηνία και πηγή.

Πώς δουλεύει: όλες οι εταιρείες καλούνται με τη βιβλιοθήκη `openai`, γιατί η Anthropic και η Google δίνουν «OpenAI-compatible» διεύθυνση. Άρα ο κώδικας των ερωτημάτων είναι ο ίδιος για κάθε μοντέλο. Δύο διαφορές που αξίζει να γραφτούν στην αναφορά:

- **Temperature:** ζητάμε `temperature = 0` για σταθερές απαντήσεις. Τα νεότερα μοντέλα Claude δεν το δέχονται, οπότε ο κώδικας ξαναστέλνει την κλήση χωρίς temperature: εκεί οι απαντήσεις αλλάζουν περισσότερο από εκτέλεση σε εκτέλεση, και γι' αυτό χρειάζονται επαναλήψεις.
- **Tokens:** στο Gemini τα «thinking» tokens χρεώνονται ως output και τα μετράμε κι αυτά.

Τα μοντέλα GPT-4o και GPT-4o mini αποσύρονται από την OpenAI στις **14/1/2027**, μετά την προθεσμία της εργασίας.

## 4. Ανέβασμα στο GitHub και στο Streamlit Cloud

> **Δύο πράγματα δεν πρέπει να ανέβουν ποτέ:** το `.streamlit/secrets.toml` (έχει τα πραγματικά API keys) και ο φάκελος `.venv` (περίπου 30.000 αρχεία). Το `.gitignore` τα εξαιρεί, **αλλά μόνο όταν ανεβάζετε με git** (βήμα 2). Στο «Upload files» του browser το `.gitignore` δεν εφαρμόζεται: ανεβαίνει ό,τι σύρετε.

1. **GitHub:** New repository → π.χ. `bpm-genai` → **Public** → **χωρίς** README, .gitignore ή license (το repository πρέπει να μείνει άδειο) → Create.
2. **Ανέβασμα με git (προτείνεται).** Στο PowerShell, από τον κεντρικό φάκελο:
   ```powershell
   git init -b main
   git add .
   git ls-files | Select-String "^\.venv/|secrets\.toml$"
   ```
   Η τρίτη εντολή **δεν πρέπει να τυπώσει τίποτα**. Αν τυπώσει κάτι, σταματήστε εδώ και μην κάνετε commit. Τα μηνύματα `LF will be replaced by CRLF` του `git add` είναι απλές προειδοποιήσεις και δεν πειράζουν. Αλλιώς:
   ```powershell
   git commit -m "BPM-GenAI"
   git remote add origin https://github.com/<user>/bpm-genai.git
   git push -u origin main
   ```
   Την πρώτη φορά το git ζητά σύνδεση στον λογαριασμό σας στο GitHub. Για αλλαγές αργότερα (π.χ. τις τελικές εκτελέσεις LLM): `git add .`, `git commit -m "..."`, `git push`.

   **Χωρίς git** (μόνο αν δεν γίνεται αλλιώς): σβήστε πρώτα τους φακέλους `__pycache__` (ξαναφτιάχνονται μόνοι τους). Μετά **Add file → Upload files** και σύρετε **μόνο** τα `app.py`, `README.md`, `requirements.txt`, `requirements-local.txt`, `.gitignore` και τους φακέλους `data` και `q1_errors` έως `q7_time_cost`: περίπου 90 αρχεία, και περίπου 25 ακόμα μετά τις εκτελέσεις LLM. Το «Upload files» δέχεται έως 100 τη φορά, άρα ανεβάστε τα σε δύο φορές (π.χ. πρώτα όλα εκτός από τον `q5_timestamp_repair`, μετά αυτόν). **Όχι** τους φακέλους `.venv` και `.streamlit`. Commit.
3. **Streamlit:** https://share.streamlit.io → **Create app** → *Deploy a public app from GitHub* → Repository `<user>/bpm-genai`, Branch `main`, Main file path `app.py`.
4. **Advanced settings:** Python 3.12 (όπως το τοπικό `.venv`). Στα **Secrets** επικολλήστε τα keys και τα μοντέλα, όπως στο `.streamlit/secrets.toml.example`: `OPENAI_API_KEY`, `GEMINI_API_KEY`, `MODEL_A_PROVIDER`, `MODEL_A_NAME`, `MODEL_B_PROVIDER`, `MODEL_B_NAME`. Έτσι ο διδάσκων βλέπει από την αρχή τα σωστά μοντέλα. **Deploy**.
5. **Όριο δαπάνης:** η εφαρμογή είναι δημόσια, άρα όποιος έχει το link καλεί τα LLMs με τα δικά σας keys. Φτιάξτε ξεχωριστά keys μόνο για την εφαρμογή, βάλτε όριο δαπάνης ή ειδοποίηση προϋπολογισμού στον λογαριασμό κάθε εταιρείας, και διαγράψτε τα keys μετά τη βαθμολόγηση.
6. Αντιγράψτε το link `https://….streamlit.app` στην αρχή αυτού του README και στην αναφορά.

Τα API keys μπαίνουν **μόνο** στα Secrets του Streamlit Cloud, ποτέ στο GitHub. Τοπικά: αντιγράψτε το `.streamlit/secrets.toml.example` ως `.streamlit/secrets.toml`, ή γράψτε τα keys στην πλαϊνή στήλη.

Οι εκτελέσεις LLM του Ερ. 5 αποθηκεύονται στο `q5_timestamp_repair/results/<log>/llm_runs/`. Αν τις ανεβάσετε στο GitHub, ο διδάσκων βλέπει τους πίνακες των Ερ. 6–7 χωρίς να ξοδέψει tokens. Για να ξεκινήσετε από την αρχή, σβήστε αυτόν τον φάκελο. Οι 11 εκτελέσεις της 26/11, με το παλιό prompt «μόνο timestamps», βρίσκονται στο `q5_timestamp_repair/archive/` και δεν μπαίνουν στους πίνακες.
