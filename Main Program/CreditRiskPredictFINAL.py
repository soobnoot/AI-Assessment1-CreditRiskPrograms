"""
=====================================================================
 CREDIT RISK PREDICTION - RULE-BASED AI (transparent "scorecard")
=====================================================================
What this program does, in plain words
--------------------------------------
For every loan account it adds up "risk points". Each rule looks at ONE
piece of information (e.g. "client type is Rural") and gives points:
    + points  = this situation was riskier than average in the history
    - points  = this situation was safer than average in the history
The total score is turned into a risk band (LOW / MEDIUM / HIGH) and a
decision (APPROVE / REVIEW / DECLINE).  Nothing is hidden: every point
can be traced back to a rule, so any decision can be explained.

Fields used (9 of the 11 columns; gender and marital status are left out)
-----------------------------------------
 ACC_NO               -> branch code (first 3 digits) + account-number length
 INVESTMENT_TOTAL     -> loan size band + "amount due vs. loan size" ratio
 ACCCURRENTBALANCE    -> balance band + "balance vs. loan size" ratio
 INF_MARITAL_STATUS   -> NOT USED in decisions (switch in STEP 0 can turn it on)
 INF_GENDER           -> NOT USED in decisions (switch in STEP 0 can turn it on)
 INSTALL_SIZE         -> installment-size band
 DUE_PAYMENT          -> overdue-amount band + ratio rule
 COMPENSATION_CHARGED -> compensation-charged rule (+ combined rule)
 CLIENT_TYPE          -> client-type rule (+ combined rule)
 REPAY_MODE           -> repayment-mode rule
 QUALITY_OF_LOAN      -> the ANSWER we want to predict (G = good, B = bad).
                         It is used to LEARN the points and to CHECK the
                         results, but never as an input to a decision
                         (that would be cheating).

How to run
----------
    pip install pandas numpy xlrd          (xlrd is needed for old .xls files)
    python credit_risk_rule_engine.py  [data_file]  [output_folder]
"""

# ---------------------------------------------------------------------
# STEP 0 - Imports and settings
# ---------------------------------------------------------------------
import sys                      # to read optional command-line arguments
from pathlib import Path        # to build file paths that work on any computer
import numpy as np              # numbers / maths
import pandas as pd             # tables (DataFrames)

# The folder this script lives in. We look for the data file HERE, so it
# doesn't matter which folder your terminal/editor was opened in.
SCRIPT_DIR = Path(__file__).resolve().parent

# Name of the data file, and where results are saved (both can be overridden
# from the command line, see "How to run" above).
DATA_FILE = sys.argv[1] if len(sys.argv) > 1 else "train-FIN_ANA_DATA.xls"
OUTPUT_DIR = sys.argv[2] if len(sys.argv) > 2 else str(SCRIPT_DIR)

# --- Tunable settings (change these to tune the engine) ---------------
POINTS_SCALE = 50          # how many points one "unit" of risk is worth
SMOOTHING = 30             # shrinks points for rare groups toward "average"
                           # (stops a group of 3 accounts from getting wild points)
STRONG_WEIGHT = 1.0        # weight for rules that predict well
WEAK_WEIGHT = 0.15         # weight for rules that predict only a little
                           # (they are still used, but can't drown out the strong ones)
LOW_CUTOFF_PCT = 60        # scores below the 60th percentile  -> LOW risk
HIGH_CUTOFF_PCT = 85       # scores above the 85th percentile  -> HIGH risk
TEST_SHARE_EVERY = 5       # every 5th "account block" goes to the test set (~20%)

# Gender and marital status are "protected attributes": in many countries
# lending law forbids using them in real credit decisions, and they added
# almost nothing to accuracy. They are now LEFT OUT of every calculation.
# (Set this to True if you ever want them back in.)
USE_PROTECTED_ATTRIBUTES = False


# ---------------------------------------------------------------------
# STEP 1 - Load the data
# ---------------------------------------------------------------------
def find_data_file(name):
    """
    Find the data file even if the folder or the name is slightly different.
    Order: (1) exact path as given, (2) next to this script, (3) the current
    folder, (4) any Excel file in those folders that looks like the dataset
    (browsers often rename downloads, e.g. 'train-FIN_ANA_DATA_ (1).xls').
    """
    folders = [SCRIPT_DIR, Path.cwd()]
    # (1) and (2)/(3): try the name as given, then inside each folder
    for candidate in [Path(name)] + [f / name for f in folders]:
        if candidate.is_file():
            return candidate
    # (4): look for a renamed copy of the TRAINING file, e.g. 'train-FIN_ANA_DATA_ (1).xls'.
    # Only files whose name STARTS like the requested name are accepted, and
    # anything with 'test' in the name is never chosen (so we can't grab the test data).
    stem = Path(name).stem.split(" (")[0].lower()           # ignore " (1)" suffixes
    found = sorted({p for f in folders for p in f.glob("*.xls*")
                    if p.stem.lower().startswith(stem) and "test" not in p.stem.lower()})
    if len(found) > 1:
        print("Warning: several similar files found:", [p.name for p in found])
    if found:
        print(f"Note: '{name}' not found, using '{found[0].name}' instead.")
        return found[0]
    # Nothing found: show the user exactly where we looked.
    listing = "\n".join(f"  {f}: {[p.name for p in f.iterdir()][:15]}" for f in folders)
    sys.exit(f"Could not find '{name}'.\nI looked in:\n{listing}\n"
             f"Fix: put the file next to this script, or run:\n"
             f"  python {Path(__file__).name} \"full/path/to/your_file.xls\"")


def load_data(name):
    """Read the spreadsheet into a pandas table."""
    path = find_data_file(name)                 # locate the file first
    print(f"Reading file: {path}")
    try:
        return pd.read_excel(path)              # works for .xls (needs xlrd) and .xlsx
    except ImportError:
        sys.exit("Reading .xls files needs the 'xlrd' package:  pip install xlrd")


# ---------------------------------------------------------------------
# STEP 2 - Clean the data (fix gaps and odd values)
# ---------------------------------------------------------------------
def clean_data(df):
    """Fill missing values with explicit 'Unknown' labels so no row is dropped."""
    df = df.copy()

    # Text columns: blanks become "Unknown" so that "we don't know" is its own group.
    df["INF_MARITAL_STATUS"] = df["INF_MARITAL_STATUS"].fillna("Unknown")
    df["INF_GENDER"] = df["INF_GENDER"].fillna("Unknown")
    df["COMPENSATION_CHARGED"] = df["COMPENSATION_CHARGED"].fillna("Unknown")

    # CLIENT_TYPE contains blanks AND a stray 0 - both mean "not recorded".
    df["CLIENT_TYPE"] = (df["CLIENT_TYPE"].astype(str).str.strip()
                         .replace({"0": "Unknown", "nan": "Unknown", "": "Unknown"}))

    # INSTALL_SIZE has blanks; keep them as NaN here, they get their own band later.
    # Money columns should be numbers (anything unreadable becomes NaN).
    for col in ["INVESTMENT_TOTAL", "ACCCURRENTBALANCE", "INSTALL_SIZE", "DUE_PAYMENT"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------
# STEP 3 - Build the "rule inputs" (turn raw fields into easy groups)
# ---------------------------------------------------------------------
def band(series, edges, labels):
    """Put a number into a labelled range, e.g. 1,500,000 -> '1-2M'."""
    return pd.cut(series, edges, labels=labels).astype(str).replace("nan", "Unknown")


def build_rule_inputs(df):
    """Create one column per rule. Each column holds the GROUP the account falls in."""
    r = pd.DataFrame(index=df.index)

    # --- From ACC_NO (the account number) ---
    acc = df["ACC_NO"].astype(str)
    r["branch"] = acc.str[:3]                       # first 3 digits = branch / product code
    acc_len = acc.str.len().astype(str)             # 11, 12 or 13 digits = account series

    # --- Strong combined rule: account series x client type x compensation ---
    # (these three only make sense TOGETHER: e.g. an 11-digit account that was
    #  charged compensation is far riskier than either fact alone suggests)
    r["account_client_compensation"] = (acc_len + " | " + df["CLIENT_TYPE"]
                                        + " | comp=" + df["COMPENSATION_CHARGED"])

    # --- Strong rule: client type on its own ---
    r["client_type"] = df["CLIENT_TYPE"]

    # --- Weak rules (small weight) ---
    r["marital_status"] = df["INF_MARITAL_STATUS"]
    r["gender"] = df["INF_GENDER"]
    r["repay_mode"] = df["REPAY_MODE"]

    # Loan size (INVESTMENT_TOTAL)
    r["loan_size"] = band(df["INVESTMENT_TOTAL"], [0, 1e6, 2e6, 5e6, 2e7, 1e12],
                          ["<1M", "1-2M", "2-5M", "5-20M", "20M+"])
    # Current balance (ACCCURRENTBALANCE)
    r["balance"] = band(df["ACCCURRENTBALANCE"], [-1, 0, 1e4, 1e5, 1e6, 1e7, 1e12],
                        ["0", "<10K", "10-100K", "100K-1M", "1-10M", "10M+"])
    # Installment size (INSTALL_SIZE) - blanks get their own "Unknown" band
    r["installment"] = band(df["INSTALL_SIZE"].fillna(-1), [-2, -0.5, 0, 1e4, 1e5, 1e6, 1e12],
                            ["Unknown", "0", "<10K", "10-100K", "100K-1M", "1M+"])
    # Overdue amount (DUE_PAYMENT)
    r["overdue_amount"] = band(df["DUE_PAYMENT"], [-1, 0, 1e4, 1e5, 1e6, 1e12],
                               ["0", "<10K", "10-100K", "100K-1M", "1M+"])
    # Overdue amount compared with loan size (how big is the problem?)
    safe_loan = df["INVESTMENT_TOTAL"].replace(0, np.nan)      # avoid dividing by zero
    r["overdue_vs_loan"] = band(df["DUE_PAYMENT"] / safe_loan, [-1, 0, 0.05, 0.25, 1, 1e9],
                                ["0", "<5%", "5-25%", "25-100%", ">100%"])
    # Balance compared with loan size
    r["balance_vs_loan"] = band(df["ACCCURRENTBALANCE"] / safe_loan, [-1, 0, 0.01, 0.05, 0.2, 1, 1e9],
                                ["0", "<1%", "1-5%", "5-20%", "20-100%", ">100%"])
    return r


# Which rules are strong / weak, and a plain-English description for explanations.
RULE_INFO = {
    "branch":                     ("Branch code (from ACC_NO)",              STRONG_WEIGHT),
    "account_client_compensation": ("Account series + client type + compensation", STRONG_WEIGHT),
    "client_type":                ("Client type",                            STRONG_WEIGHT),
    "marital_status":             ("Marital status",                         WEAK_WEIGHT),
    "gender":                     ("Gender",                                 WEAK_WEIGHT),
    "repay_mode":                 ("Repayment mode",                         WEAK_WEIGHT),
    "loan_size":                  ("Loan size (INVESTMENT_TOTAL)",           WEAK_WEIGHT),
    "balance":                    ("Current balance",                        WEAK_WEIGHT),
    "installment":                ("Installment size",                       WEAK_WEIGHT),
    "overdue_amount":             ("Overdue amount (DUE_PAYMENT)",           WEAK_WEIGHT),
    "overdue_vs_loan":            ("Overdue amount vs. loan size",           WEAK_WEIGHT),
    "balance_vs_loan":            ("Balance vs. loan size",                  WEAK_WEIGHT),
}
if not USE_PROTECTED_ATTRIBUTES:   # switch described in STEP 0
    # Remove the two rules completely, so they earn no points and
    # don't appear in the rule book or in any decision.
    for name in ("marital_status", "gender"):
        del RULE_INFO[name]


# ---------------------------------------------------------------------
# STEP 4 - Split into "learning" data and "exam" data
# ---------------------------------------------------------------------
def split_train_test(df):
    """
    Accounts of the same customer have neighbouring account numbers and look
    almost identical. If we split randomly, the exam would contain twins of
    the learning data and look better than it really is. So we keep whole
    blocks of neighbouring account numbers together.
    """
    block = df["ACC_NO"] // 10_000                 # accounts in the same block stay together
    is_test = (block % TEST_SHARE_EVERY) == 0      # ~20% of blocks become the exam set
    return df[~is_test].index, df[is_test].index


# ---------------------------------------------------------------------
# STEP 5 - Learn the points for every rule from the learning data
# ---------------------------------------------------------------------
def learn_points(rule_inputs, is_bad, train_idx):
    """
    For each group inside each rule, compare its bad-loan rate with the overall
    bad-loan rate:   points = weight * SCALE * ln(group_rate / overall_rate)
    Example: overall 11% bad, group has 22% bad -> positive points (riskier).
    """
    train_inputs, train_bad = rule_inputs.loc[train_idx], is_bad.loc[train_idx]
    overall = train_bad.mean()                         # overall bad-loan rate
    book = {}                                          # the "rule book": rule -> {group: points}
    for rule, (_, weight) in RULE_INFO.items():
        stats = train_bad.groupby(train_inputs[rule]).agg(["sum", "count"])
        # Smoothed bad rate: small groups are pulled toward the overall rate.
        rate = (stats["sum"] + SMOOTHING * overall) / (stats["count"] + SMOOTHING)
        points = weight * POINTS_SCALE * np.log(rate / overall)
        book[rule] = points.round(1).to_dict()
    return book, overall


# ---------------------------------------------------------------------
# STEP 6 - Score accounts: add up the points from every rule
# ---------------------------------------------------------------------
def score_accounts(rule_inputs, book):
    """Return (total score per account, points per rule per account)."""
    contributions = pd.DataFrame(index=rule_inputs.index)
    for rule, table in book.items():
        # A group never seen in the learning data gets 0 points (neutral).
        contributions[rule] = rule_inputs[rule].map(table).fillna(0.0)
    return contributions.sum(axis=1), contributions


# ---------------------------------------------------------------------
# STEP 7 - Turn scores into risk bands and decisions
# ---------------------------------------------------------------------
def make_cutoffs(train_scores):
    """Pick the two score cutoffs from the learning data's score distribution."""
    return (np.percentile(train_scores, LOW_CUTOFF_PCT),
            np.percentile(train_scores, HIGH_CUTOFF_PCT))


def to_band_and_decision(scores, low_cut, high_cut):
    """LOW/MEDIUM/HIGH band, plus the action a loan officer would take."""
    band_ = pd.Series("MEDIUM", index=scores.index)
    band_[scores <= low_cut] = "LOW"
    band_[scores > high_cut] = "HIGH"
    decision = band_.map({"LOW": "APPROVE", "MEDIUM": "REVIEW", "HIGH": "DECLINE"})
    return band_, decision


# ---------------------------------------------------------------------
# STEP 8 - Check how good the engine is (on the exam data)
# ---------------------------------------------------------------------
def auc_score(is_bad, scores):
    """
    AUC = chance that a randomly chosen BAD loan gets a higher score than a
    randomly chosen GOOD loan. 0.5 = coin flip, 1.0 = perfect.
    """
    ranks = scores.rank()                                   # rank every score
    n_bad, n_good = is_bad.sum(), (1 - is_bad).sum()
    return (ranks[is_bad == 1].sum() - n_bad * (n_bad + 1) / 2) / (n_bad * n_good)


def ks_score(is_bad, scores):
    """
    KS statistic = how well the scores separate BAD loans from GOOD ones.
    Sort accounts from riskiest to safest, then keep two running totals:
      - the share of ALL bad loans found so far
      - the share of ALL good loans found so far
    KS is the biggest gap between those two totals.
    0 = no separation at all, 1 = perfect separation.
    """
    table = pd.DataFrame({"bad": is_bad.values, "score": scores.values})
    # One row per distinct score, riskiest (highest) score first
    grouped = table.groupby("score")["bad"].agg(bad="sum", total="count")
    grouped = grouped.sort_index(ascending=False)
    grouped["good"] = grouped["total"] - grouped["bad"]
    # Running share of bad loans minus running share of good loans
    gap = grouped["bad"].cumsum() / grouped["bad"].sum() \
        - grouped["good"].cumsum() / grouped["good"].sum()
    return gap.max(), gap.idxmax()        # KS value, and the score where the gap is biggest


def confusion_matrix_report(is_bad, flagged, name):
    """
    Confusion matrix for one flagging rule (flagged = True means the engine
    says 'bad loan'). Also prints precision, recall and the F1 score.
    """
    # Count the four possible outcomes
    tp = int((flagged & (is_bad == 1)).sum())      # flagged and truly bad (caught)
    fp = int((flagged & (is_bad == 0)).sum())      # flagged but actually good (false alarm)
    fn = int((~flagged & (is_bad == 1)).sum())     # not flagged but truly bad (missed)
    tn = int((~flagged & (is_bad == 0)).sum())     # not flagged and good (correct)
    # Precision = how many flagged accounts were truly bad
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    # Recall = how many of all bad loans were caught
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    # F1 = a single score that balances precision and recall (0 to 1)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # Print the 2x2 table
    print(f"\nConfusion matrix - flagging {name}")
    print(f"{'':<14}{'Predicted GOOD':>16}{'Predicted BAD':>16}")
    print(f"{'Actual GOOD':<14}{tn:>16,}{fp:>16,}")
    print(f"{'Actual BAD':<14}{fn:>16,}{tp:>16,}")
    print(f"Precision {precision:.1%} | Recall {recall:.1%} | F1 score {f1:.3f}")


def evaluate(is_bad, scores, bands, label):
    """Print AUC, KS, bad rate per band, and a confusion matrix + F1 for each cutoff."""
    print(f"\n--- Results on {label} ({len(scores):,} accounts, "
          f"{is_bad.mean():.1%} bad loans) ---")
    print(f"AUC (ranking quality): {auc_score(is_bad, scores):.3f}   (0.5 = guessing, 1.0 = perfect)")
    ks, ks_at = ks_score(is_bad, scores)
    print(f"KS statistic:          {ks:.3f}   (0 = no separation, 1 = perfect; "
          f"biggest gap at score >= {ks_at:.1f})")
    print("\nActual bad-loan rate inside each risk band:")
    summary = is_bad.groupby(bands).agg(accounts="count", bad_loans="sum", bad_rate="mean")
    print(summary.reindex(["LOW", "MEDIUM", "HIGH"]).to_string(
        formatters={"bad_rate": "{:.1%}".format}))
    # Two ways of deciding who gets flagged as "bad": HIGH only, or MEDIUM and HIGH
    for name, flagged in [("HIGH only", bands == "HIGH"),
                          ("MEDIUM or HIGH", bands != "LOW")]:
        confusion_matrix_report(is_bad, flagged, name)


# ---------------------------------------------------------------------
# STEP 9 - Explain a decision (the "reason codes")
# ---------------------------------------------------------------------
def explain(contributions_row, top_n=3, min_points=3):
    """List the rules that added the most risk points for one account.
    Rules worth fewer than `min_points` are too small to count as a "reason"."""
    top = contributions_row.sort_values(ascending=False).head(top_n)
    return "; ".join(f"{RULE_INFO[rule][0]} (+{pts:.0f})"
                     for rule, pts in top.items() if pts >= min_points) \
        or "No significant risk-increasing rules"


# ---------------------------------------------------------------------
# STEP 10 - Run everything
# ---------------------------------------------------------------------
def main():
    # 10a. Load and clean the data
    raw = load_data(DATA_FILE)
    df = clean_data(raw)
    print(f"Loaded {len(df):,} accounts and {df.shape[1]} fields")

    # 10b. The answer we want to predict: 1 = bad loan (B), 0 = good loan (G)
    is_bad = (df["QUALITY_OF_LOAN"] == "B").astype(int)

    # 10c. Build rule inputs and split learning / exam data
    rule_inputs = build_rule_inputs(df)
    train_idx, test_idx = split_train_test(df)
    print(f"Learning set: {len(train_idx):,} accounts | Exam set: {len(test_idx):,} accounts")

    # 10d. Learn the rule book (points per group) from the learning set
    book, overall = learn_points(rule_inputs, is_bad, train_idx)
    print(f"Overall bad-loan rate in learning set: {overall:.1%}")

    # 10e. Score every account and choose cutoffs from the learning set
    scores, contributions = score_accounts(rule_inputs, book)
    low_cut, high_cut = make_cutoffs(scores.loc[train_idx])
    bands, decisions = to_band_and_decision(scores, low_cut, high_cut)
    print(f"Cutoffs: score <= {low_cut:.1f} = LOW | > {high_cut:.1f} = HIGH | in between = MEDIUM")

    # 10f. Check quality: learning set first, then the honest exam set
    evaluate(is_bad.loc[train_idx], scores.loc[train_idx], bands.loc[train_idx], "LEARNING set")
    evaluate(is_bad.loc[test_idx], scores.loc[test_idx], bands.loc[test_idx], "EXAM set (unseen accounts)")

    # 10g. Save the full rule book so anyone can read the points
    rows = [(rule, RULE_INFO[rule][0], RULE_INFO[rule][1], group, pts)
            for rule, table in book.items() for group, pts in table.items()]
    pd.DataFrame(rows, columns=["rule", "description", "weight", "group", "risk_points"]) \
        .to_csv(f"{OUTPUT_DIR}/rule_book.csv", index=False)

    # 10h. Save every account's score, band, decision and top reasons
    out = pd.DataFrame({
        "ACC_NO": df["ACC_NO"],
        "risk_score": scores.round(1),
        "risk_band": bands,
        "decision": decisions,
        "top_risk_reasons": contributions.apply(explain, axis=1),
        "actual_QUALITY_OF_LOAN": df["QUALITY_OF_LOAN"],
        "data_set": np.where(df.index.isin(test_idx), "exam", "learning"),
    })
    out.to_csv(f"{OUTPUT_DIR}/credit_risk_scored_accounts.csv", index=False)
    print(f"\nSaved: rule_book.csv and credit_risk_scored_accounts.csv in '{OUTPUT_DIR}'")

    # 10i. Demo: assess one brand-new applicant (same fields as the data file)
    new_account = pd.DataFrame([{
        "ACC_NO": 38010012345, "INVESTMENT_TOTAL": 1_500_000, "ACCCURRENTBALANCE": 20_000,
        "INF_MARITAL_STATUS": "M", "INF_GENDER": "F", "INSTALL_SIZE": 0.0,
        "DUE_PAYMENT": 150_000, "COMPENSATION_CHARGED": "Y", "CLIENT_TYPE": "Rural",
        "QUALITY_OF_LOAN": None, "REPAY_MODE": "N"}])       # quality is unknown for new loans
    new_clean = clean_data(new_account)
    new_score, new_contrib = score_accounts(build_rule_inputs(new_clean), book)
    new_band, new_decision = to_band_and_decision(new_score, low_cut, high_cut)
    print("\n--- Demo: assessing a new applicant ---")
    print(f"Score {new_score.iloc[0]:.1f} -> {new_band.iloc[0]} risk -> {new_decision.iloc[0]}")
    print("Main reasons:", explain(new_contrib.iloc[0]))


# Run main() only when this file is executed directly (not when imported).
if __name__ == "__main__":
    main()
