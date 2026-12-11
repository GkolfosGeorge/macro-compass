# Στήσιμο του καθημερινού mail

Ο κώδικας μένει σε αυτό το δημόσιο repo. Το workflow, τα secrets και το ημερήσιο ιστορικό μπαίνουν σε ένα
**ιδιωτικό** repo, γιατί τα snapshots περιέχουν τιμές Yahoo και ICE που δεν αναδημοσιεύονται, και τα logs των runs
ενός δημόσιου repo φαίνονται σε όλους.

## 1. Ανέβασε τον κώδικα

Το workflow κατεβάζει τον κώδικα από το `main` του δημόσιου repo, άρα πρέπει να έχει γίνει push:

```
git push origin main
```

## 2. Φτιάξε το ιδιωτικό repo

Στο GitHub: **New repository** → όνομα `macro-compass-daily` → **Private** → τσέκαρε **Add a README** → Create.

## 3. Πρόσθεσε το workflow

Μέσα στο νέο repo: **Add file → Create new file** → όνομα `.github/workflows/macro_daily.yml` → επικόλλησε όλο το
περιεχόμενο του [macro_daily.yml](macro_daily.yml) → **Commit changes**.

## 4. Secrets

Στο ιδιωτικό repo: **Settings → Secrets and variables → Actions → New repository secret**.

| Όνομα | Τι είναι |
|---|---|
| `FRED_API_KEY` | το key σου από το FRED |
| `CLAUDE_CODE_OAUTH_TOKEN` | βγαίνει με `claude setup-token` σε τερματικό (ή το ίδιο που έχει το mean reversion) |
| `GMAIL_USER` | η διεύθυνση Yahoo που στέλνει |
| `GMAIL_APP_PASSWORD` | app password του Yahoo (όχι ο κανονικός κωδικός) |
| `ALERT_RECIPIENT` | πού θα έρχεται το mail |

Τα τρία τελευταία είναι ίδια με του mean reversion. Μη γράψεις καμία τιμή σε αρχείο.

## 5. Δοκιμή

**Actions → macro-daily → Run workflow**:

1. Πρώτα με τσεκαρισμένο το `dry_run`: το mail τυπώνεται στο log του βήματος «Build and send the mail», δεν στέλνεται
   και δεν αποθηκεύεται ιστορικό.
2. Μετά χωρίς `dry_run`: έρχεται πραγματικό mail και εμφανίζονται οι φάκελοι `snapshots/` και `logs/`.

Από εκεί και πέρα τρέχει μόνο του κάθε μέρα στις 07:45 ώρα Ελλάδας. Το GitHub μπορεί να το καθυστερήσει.

## Τοπικό dry run

Από τον φάκελο του κώδικα, σε PowerShell:

```
$env:ALERT_DRY_RUN = "1"
```

```
.venv\Scripts\python macro_daily.py
```

## Να θυμάσαι

- Ό,τι κάνεις push στο `main` του δημόσιου repo τρέχει στο αμέσως επόμενο mail.
- Το Claude CLI είναι καρφωμένο στην έκδοση 2.1.337· αναβαθμίζεται αλλάζοντας το workflow.
- Αν δεν έρθει mail ούτε mail σφάλματος, κοίτα το tab **Actions**.
