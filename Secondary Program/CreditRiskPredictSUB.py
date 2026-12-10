"""
Rule-based credit-risk scorecard (transparent, no ML at prediction time).

Target: QUALITY_OF_LOAN (B = bad loan, G = good loan). Higher score = riskier.
Points = rounded log-odds of each bin's bad-rate vs. the 11% base rate (x10), learned
on a 70% training split. Uses 5 predictors; gender and marital status are deliberately NOT used (fair-lending risk, ~no signal).
Missing values score 0
(neutral) and are flagged in the reasons, so no row is ever dropped.

Usage:
    python credit_risk_rules.py input.csv output.csv
    from credit_risk_rules import assess
"""
import sys

def _n(x):
    try:
        return 0.0 if x is None or x != x else float(x)
    except (TypeError, ValueError):
        return 0.0

def _s(x):
    return None if x is None or x != x else str(x).strip()

RULES = [
    ("Compensation charged = Y",            lambda r: _s(r.get("COMPENSATION_CHARGED")) == "Y",          +4),
    ("Compensation charged = N",            lambda r: _s(r.get("COMPENSATION_CHARGED")) == "N",          -4),
    ("Client type = Rural",                 lambda r: _s(r.get("CLIENT_TYPE")) == "Rural",               +1),
    ("Client type = Semi-urban",            lambda r: _s(r.get("CLIENT_TYPE")) == "Semi-urban",          -2),
    ("Client type = Urban",                 lambda r: _s(r.get("CLIENT_TYPE")) == "Urban",              -19),
    ("Installment size 1-30,000",           lambda r: 0 < _n(r.get("INSTALL_SIZE")) <= 30000,            -6),
    ("Installment size > 30,000",           lambda r: _n(r.get("INSTALL_SIZE")) > 30000,                 -1),
    ("Due payment 1-100,000",               lambda r: 0 < _n(r.get("DUE_PAYMENT")) <= 100000,            +2),
    ("Due payment > 100,000",               lambda r: _n(r.get("DUE_PAYMENT")) > 100000,                 -1),
    ("Current balance 600k-1M",             lambda r: 600000 < _n(r.get("ACCCURRENTBALANCE")) <= 1e6,    +3),
    ("Current balance > 1M",                lambda r: _n(r.get("ACCCURRENTBALANCE")) > 1e6,              -1),
]

def band(score):
    if score <= -4: return "LOW"      # holdout: ~5% bad
    if score <= 1:  return "MEDIUM"   # holdout: ~9% bad
    return "HIGH"                     # holdout: ~17.5% bad (base rate 11%)

DECISION = {"LOW": "Approve", "MEDIUM": "Approve with standard monitoring",
            "HIGH": "Manual review / tighter terms"}

def assess(row):
    fired = [(d, p) for d, t, p in RULES if t(row)]
    score = sum(p for _, p in fired)
    missing = [c for c in ("COMPENSATION_CHARGED", "CLIENT_TYPE")
               if _s(row.get(c)) in (None, "", "0")]
    reasons = "; ".join(f"{d} ({p:+d})" for d, p in fired)
    if missing:
        reasons += ("; " if reasons else "") + "Missing/unknown, scored neutral: " + ", ".join(missing)
    b = band(score)
    return {"score": score, "risk_band": b, "decision": DECISION[b], "reasons": reasons}


# ---------------------------------------------------------------------------------
# EVALUATION REPORT
# ---------------------------------------------------------------------------------
def _auc(y, score):
    """ROC AUC via rank statistic (no sklearn needed)."""
    import pandas as pd
    r = pd.Series(score).rank(method="average").to_numpy()
    y = pd.Series(y).to_numpy()
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def _split(full, y):
    """70/30 stratified split. Uses sklearn if it imports cleanly (exactly reproduces the
    split the points were learned on); otherwise falls back to a numpy stratified split."""
    try:
        from sklearn.model_selection import train_test_split
        return train_test_split(full, test_size=0.3, random_state=42, stratify=y)
    except Exception as e:
        import numpy as np
        print(f"[note] scikit-learn unavailable ({type(e).__name__}); using a numpy 70/30 stratified split.")
        rng = np.random.RandomState(42)
        test_idx = []
        for cls in (0, 1):
            idx = np.where(y.to_numpy() == cls)[0]
            rng.shuffle(idx)
            test_idx.extend(idx[: int(round(len(idx) * 0.3))])
        mask = np.zeros(len(full), dtype=bool); mask[test_idx] = True
        return full[~mask], full[mask]

def report(d, title):
    import pandas as pd
    y = (d["QUALITY_OF_LOAN"] == "B").astype(int)
    n, bad = len(d), int(y.sum())
    base = bad / n
    print(f"\n--- Results on {title} set ({n:,} accounts, {base:.1%} bad loans) ---")
    print(f"AUC (ranking quality): {_auc(y, d['score']):.3f}   (0.5 = guessing, 1.0 = perfect)")

    print("\nActual bad-loan rate inside each risk band:")
    rows = []
    for b in ["LOW", "MEDIUM", "HIGH"]:
        m = d["risk_band"] == b
        a, bl = int(m.sum()), int(y[m].sum())
        rows.append((b, a, a / n, bl, bl / a if a else 0, (bl / a) / base if a else 0, bl / bad if bad else 0))
    print(f"{'':8}{'accounts':>9}{'%accts':>8}{'bad_loans':>11}{'bad_rate':>10}{'lift':>7}{'%of_bad':>9}")
    for b, a, pa, bl, br, lift, pb in rows:
        print(f"{b:8}{a:>9,}{pa:>8.1%}{bl:>11,}{br:>10.1%}{lift:>6.2f}x{pb:>9.1%}")

    def flag(mask, label):
        tp, fp = int(y[mask].sum()), int((1 - y[mask]).sum())
        fn, tn = bad - tp, int(((1 - y) & ~mask).sum())
        rec, prec = tp / bad, (tp / mask.sum() if mask.sum() else 0)
        print(f"Flagging {label:<16}: catches {rec:.0%} of bad loans, "
              f"{prec:.0%} of flagged accounts are truly bad")
        print(f"{'':25}(caught {tp:,} | false alarms {fp:,} | missed {fn:,} | correctly cleared {tn:,})")
    print()
    flag(d["risk_band"] == "HIGH", "HIGH only")
    flag(d["risk_band"].isin(["MEDIUM", "HIGH"]), "MEDIUM or HIGH")

    print("\nScore distribution:  min %d | median %d | max %d" %
          (d["score"].min(), d["score"].median(), d["score"].max()))

if __name__ == "__main__":
    import pandas as pd
    import os, glob
    here = os.path.dirname(os.path.abspath(__file__))
    if len(sys.argv) > 1:
        src = sys.argv[1]
    else:
        hits = glob.glob(os.path.join(here, "**", "train-FIN_ANA_DATA*.xls*"), recursive=True)
        if not hits:
            raise SystemExit("Couldn't find train-FIN_ANA_DATA*.xls under: " + here)
        src = hits[0]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "scored_accounts.csv")
    print("Reading:", src)
    df = pd.read_excel(src, dtype={"ACC_NO": str}) if src.lower().endswith((".xls", ".xlsx")) \
         else pd.read_csv(src, dtype={"ACC_NO": str})
    out = pd.DataFrame([assess(r) for r in df.to_dict("records")])
    full = pd.concat([df, out], axis=1)
    full.to_csv(dst, index=False)
    print(f"{len(df):,} rows scored -> {dst}")
    print("\nRisk band counts (all accounts):"); print(full["risk_band"].value_counts().to_string())

    # Same 70/30 split the points were learned on (learning = 70%, test = 30%)
    y = (full["QUALITY_OF_LOAN"] == "B").astype(int)
    learn, test = _split(full, y)
    report(learn, "LEARNING")
    report(test, "TEST (unseen)")
    report(full, "FULL")
