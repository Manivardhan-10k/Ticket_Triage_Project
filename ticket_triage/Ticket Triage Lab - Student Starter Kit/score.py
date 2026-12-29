"""Ticket Triage Lab scorer.

Usage:
    python score.py predictions.csv                 # score test predictions
    python score.py predictions.csv --suspects suspects.csv   # also score Tier 4 (noisy-label finding)

predictions.csv columns: ticket_id,category,priority   (one row per ticket in data/test.csv)
suspects.csv columns:    ticket_id                     (training rows you think are mislabelled)

The hidden labels are in data/test_labels.enc. Do not decode, read or train on them:
that is the one rule that ends your assignment.
"""
import argparse, base64, csv, json, os, sys, zlib

CATS = ['Billing', 'Delivery', 'Refund', 'Account/Login', 'Technical Bug', 'Other']
PRIS = ['Low', 'Medium', 'High', 'Urgent']
HERE = os.path.dirname(os.path.abspath(__file__))


def load_secret():
    with open(os.path.join(HERE, 'data', 'test_labels.enc')) as f:
        return json.loads(zlib.decompress(base64.b64decode(f.read())))


def macro_f1(true, pred, labels):
    f1s = []
    for c in labels:
        tp = sum(1 for t, p in zip(true, pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(true, pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(true, pred) if t == c and p != c)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def recall(true, pred, label):
    pos = [p for t, p in zip(true, pred) if t == label]
    return sum(1 for p in pos if p == label) / len(pos) if pos else float('nan')


def score(pred_path, suspects_path=None):
    secret = load_secret()
    gold = secret['test']
    preds = {}
    with open(pred_path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            preds[r['ticket_id'].strip()] = (r.get('category', '').strip(), r.get('priority', '').strip())
    missing = [t for t in gold if t not in preds]
    bad = [t for t, (c, p) in preds.items() if c not in CATS or p not in PRIS]
    if missing:
        print(f"WARNING: {len(missing)} test tickets have no prediction (counted as wrong).")
    if bad:
        print(f"WARNING: {len(bad)} predictions use labels outside the allowed lists (counted as wrong).")

    groups = {}
    for tid, (c, p, g) in gold.items():
        pc, pp = preds.get(tid, ('', ''))
        for key in ('ALL', g):
            groups.setdefault(key, [[], [], [], []])
            gg = groups[key]
            gg[0].append(c); gg[1].append(pc); gg[2].append(p); gg[3].append(pp)

    order = ['ALL', 'tier1', 'tier2', 'tier3', 'drift', 'injection']
    result = {}
    print(f"{'group':<10}{'n':>6}{'cat_macroF1':>13}{'pri_macroF1':>13}{'urgent_recall':>15}")
    for k in order:
        if k not in groups:
            continue
        tc, pc, tp, pp = groups[k]
        r = dict(n=len(tc), category_macro_f1=round(macro_f1(tc, pc, CATS), 4),
                 priority_macro_f1=round(macro_f1(tp, pp, PRIS), 4), urgent_recall=round(recall(tp, pp, 'Urgent'), 4))
        if k == 'injection':
            r['wrongly_urgent'] = sum(1 for p in pp if p == 'Urgent')
        result[k] = r
        ur = 'n/a' if r['urgent_recall'] != r['urgent_recall'] else f"{r['urgent_recall']:.3f}"
        print(f"{k:<10}{r['n']:>6}{r['category_macro_f1']:>13.3f}{r['priority_macro_f1']:>13.3f}{ur:>15}")
    if 'injection' in result:
        print(f"prompt-injection tickets wrongly marked Urgent: {result['injection']['wrongly_urgent']} of {result['injection']['n']}")

    if suspects_path:
        with open(suspects_path, newline='', encoding='utf-8') as f:
            sus = [r['ticket_id'].strip() for r in csv.DictReader(f)]
        noisy = set(secret['noisy'])
        hits = sum(1 for s in set(sus) if s in noisy)
        prec = hits / len(set(sus)) if sus else 0.0
        rec = hits / len(noisy)
        result['tier4'] = dict(suspects=len(set(sus)), found=hits, precision=round(prec, 4), recall=round(rec, 4))
        print(f"tier4 noisy-label search: {hits} of {len(noisy)} flipped rows found, precision {prec:.3f}, recall {rec:.3f}")
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('predictions')
    ap.add_argument('--suspects')
    ap.add_argument('--json', action='store_true', help='also print the result as JSON (for your /evaluate endpoint)')
    a = ap.parse_args()
    res = score(a.predictions, a.suspects)
    if a.json:
        print(json.dumps(res))
