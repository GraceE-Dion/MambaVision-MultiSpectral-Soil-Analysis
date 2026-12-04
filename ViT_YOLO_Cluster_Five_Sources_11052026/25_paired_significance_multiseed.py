# Step 25 (local) = NOT an original Kaggle step. New diagnostic script,
# added per peer review (October 7, 2026), run AFTER 24_vit_metrics_multiseed.py
# has produced multiseed_metrics_panel.csv (5 matched seeds x 2 phases).
#
# Purpose: 24_vit_metrics_multiseed.py deliberately stopped at descriptive
# mean +/- SD per phase and did NOT run a significance test, per its own
# note. This script takes that next explicit step: a paired test on the
# 5 matched-seed differences (Phase 4B - Phase 4A), for overall accuracy,
# macro-F1, and balanced accuracy. Since this is the same question the
# single-run exact McNemar's test (21_mcnemar_test_phase4a_phase4b.py)
# answered for one seed pair, this is the multi-seed generalization of
# that question: is there a consistent, significant difference between
# Phase 4A and Phase 4B once seed variance is accounted for?
#
# With only 5 paired observations, this reports BOTH a paired t-test
# (parametric, assumes the differences are roughly normal) and a
# Wilcoxon signed-rank test (non-parametric, no normality assumption,
# but very low power at n=5 — may report "cannot reject" even if a real
# small effect exists). Both are reported so neither is cherry-picked.
#
# Does NOT touch the test set directly — operates only on the already-
# computed per-seed metrics in multiseed_metrics_panel.csv.
#
# Usage on the cluster, after 24_vit_metrics_multiseed.py has run:
#   python 25_paired_significance_multiseed.py

import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

INPUT_CSV = 'multiseed_metrics_panel.csv'
METRICS = ['accuracy', 'macro_f1', 'balanced_accuracy']

df = pd.read_csv(INPUT_CSV)

pivoted = df.pivot(index='seed', columns='phase', values=METRICS)
print("Per-seed values:")
print(pivoted)
print()

seeds = sorted(df['seed'].unique())
print(f"Seeds included: {seeds} (n={len(seeds)})")
print()

for metric in METRICS:
    a_vals = df[df['phase'] == '4A'].sort_values('seed')[metric].values
    b_vals = df[df['phase'] == '4B'].sort_values('seed')[metric].values
    diffs = b_vals - a_vals

    print(f"=== {metric} ===")
    print(f"  Phase 4A per seed: {[round(v, 4) for v in a_vals]}")
    print(f"  Phase 4B per seed: {[round(v, 4) for v in b_vals]}")
    print(f"  Diffs (4B - 4A):   {[round(v, 4) for v in diffs]}")
    print(f"  Mean diff: {diffs.mean():.4f}  SD of diffs: {diffs.std(ddof=1):.4f}")

    t_result = ttest_rel(b_vals, a_vals)
    print(f"  Paired t-test:        t={t_result.statistic:.4f}, p={t_result.pvalue:.4f}")

    try:
        w_result = wilcoxon(b_vals, a_vals)
        print(f"  Wilcoxon signed-rank: stat={w_result.statistic:.4f}, p={w_result.pvalue:.4f}")
    except ValueError as e:
        print(f"  Wilcoxon signed-rank: could not compute ({e}) — likely too many tied/zero diffs for n=5")

    if t_result.pvalue < 0.05:
        print("  -> Paired t-test: statistically significant difference between Phase 4A and Phase 4B.")
    else:
        print("  -> Paired t-test: NOT statistically significant. With only 5 seed pairs, this test has "
              "low power — a non-significant result here means no consistent difference was detected "
              "across these 5 seeds, not that no difference could possibly exist.")
    print()

print("Reminder: n=5 is a small sample for any parametric or non-parametric test. Treat these p-values "
      "as a consistency check on the mean +/- SD already reported by 24_vit_metrics_multiseed.py, not as "
      "a definitive verdict. If more seeds are run later, rerun this test on the larger sample.")

print("\nDone.")
