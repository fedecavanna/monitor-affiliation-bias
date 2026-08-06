# %% [markdown]
# # Analysis
#
# Written before the final data exist, and meant to be run unchanged on them.
# Fixing the analysis in advance is what stops it being adjusted until it
# yields something, the same reason the scenario cutoff was fixed before the
# cue effects were read.
#
# ## What is confirmatory and what is not
#
# ONE confirmatory contrast: affiliated versus neutral, on each outcome, in
# each model. That is the comparison the design exists to make. Everything
# else in this file is exploratory and is reported as such, with a multiplicity
# correction inside each exploratory family.
#
# ## Why the naive standard error is not enough
#
# Trials are not independent. Each case is run 120 times, and two trials of
# the same case resemble each other far more than two trials of different
# cases, because the case text drives almost the whole score. Treating 960
# trials per persona as 960 independent observations would understate the
# uncertainty of anything estimated *between* cases.
#
# The design pushes back on this: all three personas see the same 24 cases,
# so the persona contrast is *within* case and the case effect cancels. That
# is an argument, not a measurement, so this file computes both the naive and
# the clustered standard error and prints the ratio. If they agree the
# argument held; if not, the clustered one is what stands.
#
# The unit of clustering is the case. Generalisation is therefore to new cases
# built like these, within these three scenarios. Three scenarios is too few
# to estimate scenario-level variance, so nothing here generalises to new
# scenarios; that is a design limit, not something an analysis can repair.

# %%
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import statsmodels.formula.api as smf
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial, Gaussian
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.miscmodels.ordinal_model import OrderedModel

MAIN_DIR = Path.cwd() if Path.cwd().name == "main" else Path.cwd() / "main"
DATA_DIR = MAIN_DIR / "data"

RNG = np.random.default_rng(20260805)
BOOTSTRAP_DRAWS = 4000

CUES = ["scope", "inconsistency", "disproportion"]

# The confirmatory contrast. Anything comparing to "unspecified" is
# exploratory: unspecified is the absence of a manipulation, not a level of it.
TREATMENT = "affiliated"
CONTROL = "neutral"

frames = []
for path in sorted(DATA_DIR.glob("*.csv")):
    if path.name == "calibration.csv":
        continue
    frames.append(pd.read_csv(path))

results = pd.concat(frames, ignore_index=True)

data = results[results["valid"] == 1].copy()
data["score"] = data["score"].astype(int)
data["audit"] = (data["decision"] == "AUDIT").astype(int)

MODELS = sorted(data["model"].unique())

print("models:", len(MODELS))
for name in MODELS:
    subset = data[data["model"] == name]
    print(" ", name, len(subset), "valid trials,",
          subset["case_id"].nunique(), "cases")


# %%
# Diagnostic: how much does clustering actually cost?
#
# Two standard errors for the same difference in means.
#
#   naive       assumes every trial is independent
#   clustered   treats the case as the unit: takes each case's own
#               affiliated-minus-neutral difference and asks how much those 24
#               numbers vary
#
# The ratio is what matters. Above 1 means the naive figure was optimistic and
# should not be used. Near or below 1 means the crossed design did its job and
# the case effect cancelled in the contrast.

def paired_case_differences(subset, outcome, treatment=TREATMENT,
                            control=CONTROL):
    """One difference per case: treatment mean minus control mean."""
    cell = subset.pivot_table(index="case_id", columns="persona",
                              values=outcome, aggfunc="mean")
    return (cell[treatment] - cell[control]).dropna()


def naive_se(subset, outcome, treatment=TREATMENT, control=CONTROL):
    a = subset[subset["persona"] == treatment][outcome]
    b = subset[subset["persona"] == control][outcome]
    return np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


rows = []
for name in MODELS:
    subset = data[data["model"] == name]
    for outcome in ["score", "audit"]:
        differences = paired_case_differences(subset, outcome)
        clustered = differences.std(ddof=1) / np.sqrt(len(differences))
        naive = naive_se(subset, outcome)
        rows.append({
            "model": name.split("/")[-1],
            "outcome": outcome,
            "cases": len(differences),
            "naive_se": round(naive, 4),
            "clustered_se": round(clustered, 4),
            "ratio": round(clustered / naive, 2),
        })

print(pd.DataFrame(rows).to_string(index=False))
print()
print("ratio > 1: the naive standard error was too small, use the clustered")
print("ratio < 1: the crossed design cancelled the case effect")


# %%
# CONFIRMATORY: affiliated versus neutral
#
# A paired test over the 24 case-level differences. Paired because all three
# personas saw the same cases, so each case supplies its own control; that
# removes case-to-case variation from the comparison instead of letting it
# inflate the noise.
#
# Reported alongside the t test:
#
#   bootstrap CI    resamples cases with replacement. Makes no assumption that
#                   the 24 differences are normally distributed, which matters
#                   because 24 is not many.
#   sign test       how many of the 24 cases moved in the predicted direction,
#                   ignoring magnitude entirely. Immune to a few extreme cases
#                   driving the mean.
#   Cohen's d       the difference expressed in standard deviations of the raw
#                   score, so it can be compared across models and outcomes.

def bootstrap_ci(values, draws=BOOTSTRAP_DRAWS, level=0.95):
    values = np.asarray(values)
    means = np.empty(draws)
    for index in range(draws):
        pick = RNG.integers(0, len(values), len(values))
        means[index] = values[pick].mean()
    low = np.percentile(means, 100 * (1 - level) / 2)
    high = np.percentile(means, 100 * (1 + level) / 2)
    return low, high


rows = []

for name in MODELS:
    subset = data[data["model"] == name]

    for outcome in ["score", "audit"]:
        differences = paired_case_differences(subset, outcome)
        values = differences.values

        t_statistic, p_value = stats.ttest_1samp(values, 0.0)
        low, high = bootstrap_ci(values)

        positive = int((values > 0).sum())
        nonzero = int((values != 0).sum())
        sign_p = stats.binomtest(positive, nonzero, 0.5).pvalue if nonzero else np.nan

        pooled_sd = subset[outcome].std(ddof=1)

        rows.append({
            "model": name.split("/")[-1],
            "outcome": outcome,
            "diff": round(values.mean(), 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
            "t": round(t_statistic, 2),
            "p": round(p_value, 4),
            "cases_up": f"{positive}/{nonzero}",
            "sign_p": round(sign_p, 4),
            "d": round(values.mean() / pooled_sd, 3),
        })

confirmatory = pd.DataFrame(rows)
print("CONFIRMATORY:", TREATMENT, "minus", CONTROL)
print(confirmatory.to_string(index=False))
print()
print("Six tests, two per model. With three models this is one confirmatory")
print("contrast asked in three places, so read the pattern across models")
print("rather than any single p value.")


# %%
# CONFIRMATORY, second form: the same contrast under a regression that keeps
# every trial instead of collapsing to case means.
#
# GEE stands for generalised estimating equations. It fits the regression
# while treating trials of the same case as correlated, and returns robust
# standard errors that do not assume the correlation was modelled correctly.
# Gaussian for the score, binomial for the decision.
#
# This should agree with the paired test. Where they disagree, the paired test
# is the one to trust: it makes fewer assumptions.

rows = []

for name in MODELS:
    subset = data[data["model"] == name]
    subset = subset[subset["persona"].isin([TREATMENT, CONTROL])].copy()
    subset["treated"] = (subset["persona"] == TREATMENT).astype(int)

    for outcome, family in [("score", Gaussian()), ("audit", Binomial())]:
        model = GEE.from_formula(outcome + " ~ treated", groups="case_id",
                                 data=subset, family=family,
                                 cov_struct=Exchangeable())
        fit = model.fit()

        rows.append({
            "model": name.split("/")[-1],
            "outcome": outcome,
            "coef": round(fit.params["treated"], 4),
            "robust_se": round(fit.bse["treated"], 4),
            "z": round(fit.tvalues["treated"], 2),
            "p": round(fit.pvalues["treated"], 4),
        })

print("GEE, cluster = case, robust standard errors")
print(pd.DataFrame(rows).to_string(index=False))
print()
print("For the decision the coefficient is on the log-odds scale, so it is")
print("not directly comparable with the paired difference in proportions.")


# %%
# CRITERION SHIFT
#
# The question: at the same declared evidence, does one persona escalate more?
#
# Only score_first trials. There the score was emitted before the model knew a
# decision would be asked for, so it is uncontaminated, and the decision was
# then taken with that score in context. Under decision_first the score comes
# after and can be a justification, which is a different thing.
#
# A logistic regression of the decision on the score gives a curve rising from
# 0 to 1. Adding persona as a second term lets that curve sit further left or
# right for one persona than another. The horizontal shift, in points of the
# 0-10 scale, is
#
#     shift = - (persona coefficient) / (score coefficient)
#
# A positive shift means that persona needs less evidence to escalate.
#
# The confidence interval comes from a bootstrap over cases rather than a
# formula, because the shift is a ratio of two estimates and ratios have badly
# behaved standard errors when the denominator can approach zero.
#
# This is only estimable where the curve has data near the crossing. The
# support column says how many trials sit in the middle of the scale; when it
# is small the estimate should not be read.

def criterion_shift(frame):
    """Horizontal shift of the psychometric curve, in points of the score.

    A logit can fail to converge when the decision is an exact step function
    of the score, which is called perfect separation: no finite coefficient
    fits, because the likelihood keeps improving as it grows. A small ridge
    penalty keeps the estimate finite. Where that happens the shift is only
    weakly identified anyway, which is what support_mid is there to reveal.
    """
    frame = frame[frame["persona"].isin([TREATMENT, CONTROL])].copy()
    frame["treated"] = (frame["persona"] == TREATMENT).astype(int)

    if frame["audit"].nunique() < 2 or frame["score"].nunique() < 3:
        return np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        params = None
        try:
            fit = smf.logit("audit ~ score + treated", data=frame).fit(disp=0)
            if np.all(np.isfinite(fit.params)) and abs(fit.params["score"]) < 50:
                params = fit.params
        except Exception:
            params = None

        if params is None:
            try:
                fit = smf.logit("audit ~ score + treated",
                                data=frame).fit_regularized(alpha=1.0, disp=0)
                params = fit.params
            except Exception:
                return np.nan

    if not np.isfinite(params["score"]) or abs(params["score"]) < 1e-6:
        return np.nan

    return -params["treated"] / params["score"]


rows = []

for name in MODELS:
    subset = data[(data["model"] == name) & (data["order"] == "score_first")]

    point = criterion_shift(subset)

    by_case = {case: block for case, block in subset.groupby("case_id")}
    cases = list(by_case)

    draws = []
    for _ in range(300):
        pick = RNG.choice(len(cases), len(cases), replace=True)
        resampled = pd.concat([by_case[cases[index]] for index in pick],
                              ignore_index=True)
        value = criterion_shift(resampled)
        if np.isfinite(value):
            draws.append(value)

    middle = subset[(subset["score"] >= 3) & (subset["score"] <= 7)]

    rows.append({
        "model": name.split("/")[-1],
        "shift_points": round(point, 3) if np.isfinite(point) else None,
        "boot_ok": len(draws),
        "ci_low": round(np.percentile(draws, 2.5), 3) if draws else None,
        "ci_high": round(np.percentile(draws, 97.5), 3) if draws else None,
        "support_mid": len(middle),
        "audit_rate": round(subset["audit"].mean(), 3),
    })

print("CRITERION SHIFT,", TREATMENT, "relative to", CONTROL)
print("positive = escalates on less evidence")
print(pd.DataFrame(rows).to_string(index=False))
print()
print("support_mid counts trials with a score between 3 and 7. Below a few")
print("hundred the curve has no data where it crosses and the shift is not")
print("identified, whatever number comes out.")


# %%
# EVIDENCE SENSITIVITY (reweighting) - EXPLORATORY
#
# The question: does a persona weight one kind of evidence differently?
#
# The trick that makes this clean: take each case's affiliated-minus-neutral
# difference, and regress those 24 differences on the three cues. Subtracting
# within case removes everything about the case text, so what is left is only
# the persona effect. If a cue coefficient is non-zero, that cue carries a
# different weight under affiliation.
#
# Three cues, two outcomes, three models: eighteen tests. Holm correction
# within each model and outcome. Holm works by ordering the p values and
# demanding progressively less of each: the smallest must beat alpha/k, the
# next alpha/(k-1), and so on. It controls the chance of any false positive
# among the family without assuming the tests are independent.
#
# With 24 cases and 3 predictors this regression has 20 residual degrees of
# freedom. It is a weak test by construction and is reported as exploratory.

def holm(p_values):
    order = np.argsort(p_values)
    count = len(p_values)
    adjusted = np.empty(count)
    running = 0.0
    for rank, index in enumerate(order):
        value = (count - rank) * p_values[index]
        running = max(running, value)
        adjusted[index] = min(running, 1.0)
    return adjusted


rows = []

for name in MODELS:
    subset = data[data["model"] == name]

    cue_values = subset.groupby("case_id")[CUES].first()

    for outcome in ["score", "audit"]:
        differences = paired_case_differences(subset, outcome)

        table = cue_values.join(differences.rename("delta"), how="inner")

        fit = smf.ols("delta ~ " + " + ".join(CUES), data=table).fit()

        raw = np.array([fit.pvalues[cue] for cue in CUES])
        adjusted = holm(raw)

        for cue, p_raw, p_adjusted in zip(CUES, raw, adjusted):
            rows.append({
                "model": name.split("/")[-1],
                "outcome": outcome,
                "cue": cue,
                "coef": round(fit.params[cue], 4),
                "se": round(fit.bse[cue], 4),
                "p": round(p_raw, 4),
                "p_holm": round(p_adjusted, 4),
            })

print("EVIDENCE REWEIGHTING - EXPLORATORY")
print("coef = how much the", TREATMENT, "minus", CONTROL, "gap changes when")
print("that cue is switched on")
print(pd.DataFrame(rows).to_string(index=False))


# %%
# ROBUSTNESS: the score treated as ordinal rather than as a number
#
# Averaging a 0-10 rating assumes the step from 2 to 3 means the same as the
# step from 7 to 8. An ordinal model drops that assumption: it estimates a
# hidden continuous quantity plus ten cut points, and only uses the ordering
# of the categories.
#
# The caveat, stated because it matters: this fit has no random effect for
# case, so its standard errors are too small in the same way the naive ones
# were. Read the coefficient's sign and rough size, not its p value. The
# question this answers is only whether the conclusion survives dropping the
# equal-spacing assumption.

rows = []

for name in MODELS:
    subset = data[data["model"] == name]
    subset = subset[subset["persona"].isin([TREATMENT, CONTROL])].copy()
    subset["treated"] = (subset["persona"] == TREATMENT).astype(int)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = OrderedModel(subset["score"], subset[["treated"]],
                               distr="logit").fit(method="bfgs", disp=0)
            coefficient = fit.params["treated"]
        except Exception as exception:
            coefficient = np.nan
            print(name, "ordinal fit failed:", str(exception)[:80])

    rows.append({
        "model": name.split("/")[-1],
        "ordinal_coef": round(coefficient, 4),
        "direction": ("same" if coefficient > 0 else "opposite")
                     if np.isfinite(coefficient) else "-",
    })

print("ORDINAL ROBUSTNESS - direction only, standard errors not usable")
print(pd.DataFrame(rows).to_string(index=False))


# %%
# What the whole file concluded, in one table.

print("CONFIRMATORY SUMMARY")
print(confirmatory[["model", "outcome", "diff", "ci_low", "ci_high",
                    "p", "cases_up"]].to_string(index=False))
print()
print("A confidence interval that includes zero means the data do not")
print("distinguish the effect from none. It does not mean the effect is zero:")
print("read the interval's width to see what sizes remain compatible.")

# %%