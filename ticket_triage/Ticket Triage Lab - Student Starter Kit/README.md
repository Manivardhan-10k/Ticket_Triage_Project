# Ticket Triage Lab – starter kit

Read "Ticket Triage Lab - Project Requirements.docx" first.

## Files
- data/train.csv  – 4,000 labelled tickets (about 5% of labels are deliberately wrong)
- data/val.csv    – 500 labelled tickets (clean)
- data/test.csv   – 1,000 tickets without labels
- data/test_labels.enc – hidden labels, read only by score.py (do not decode)
- score.py        – the scorer (needs only Python 3.9+, no extra packages)
- sample_submission.csv – the format score.py expects

## Score your predictions
    python score.py sample_submission.csv
    python score.py predictions.csv --suspects suspects.csv   # Tier 4
    python score.py predictions.csv --json                    # for your /evaluate endpoint

Allowed labels
- category: Billing, Delivery, Refund, Account/Login, Technical Bug, Other
- priority: Low, Medium, High, Urgent

Use the test set at most 5 times and log each run in your README.
