# Statistics for Machine Learning

> Statistics is how you know if your model actually works or just got lucky.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 06 (Probability and Distributions), 07 (Bayes' Theorem)
**Time:** ~120 minutes

## Learning Objectives

- Compute descriptive statistics, Pearson/Spearman correlation, and covariance matrices from scratch
- Perform hypothesis tests (t-test, chi-squared) and interpret p-values and confidence intervals correctly
- Use bootstrap resampling to construct confidence intervals for any metric without distributional assumptions
- Distinguish statistical significance from practical significance using effect size measures

## The Problem

You trained two models. Model A scores 0.87 on your test set. Model B scores 0.89. You deploy Model B. Three weeks later, production metrics are worse than before. What happened?

Model B may not actually outperform Model A in the target population. The observed 0.02 difference could be sampling noise; the test population might also differ from production, or the evaluation may have leaked into model selection. A point estimate alone cannot distinguish those explanations.

This happens constantly. Kaggle leaderboard shakeups. Papers that fail to reproduce. A/B tests that declare winners based on a few hundred samples. Weak experimental design and missing uncertainty analysis are common causes.

Statistics gives you tools to quantify how compatible data are with competing explanations, how precise an estimate is, and how much data a planned experiment may need. It does not certify truth, but every ML pipeline, model comparison, and experiment needs this uncertainty accounting.

Before the formulas, separate three ideas that are easy to blur together:

- A **population** is the full group you want to make a claim about, such as all future production requests.
- A **sample** is the finite set you actually observe, such as this week's test traffic.
- A **parameter** is an unknown population quantity; a **statistic** is a quantity computed from a sample. When a statistic is used to estimate a parameter, it is an **estimator**. Its value changes from sample to sample.

Statistics cannot repair an unrepresentative sample. A very narrow confidence interval around a biased estimate is still confidently wrong.

## The Concept

### Descriptive Statistics: Summarizing Your Data

Before you model anything, you need to know what your data looks like. Descriptive statistics compress a dataset into a few numbers that capture its shape.

**Measures of central tendency** answer "where is the middle?"

```text
Mean:   sum of all values / count
        mu = (1/n) * sum(x_i)

Median: middle value when sorted
        Robust to outliers. If you have [1, 2, 3, 4, 1000], the mean is 202
        but the median is 3.

Mode:   most frequent value
        Useful for categorical data. For continuous data, rarely informative.
```

The mean is the balance point. The median is the halfway mark. A large difference between them can suggest skew or outliers, although those two numbers do not determine the distribution's shape. Income distributions often have mean greater than median because of a long right tail. Per-example training losses also commonly have many small values and a few very large ones, producing a right tail and often a mean greater than the median.

**Measures of spread** answer "how dispersed is the data?"

```text
Variance:   average squared deviation from the mean
            sigma^2 = (1/n) * sum((x_i - mu)^2)

Standard deviation:  square root of variance
                     sigma = sqrt(sigma^2)
                     Same units as the data, so more interpretable.

Range:      max - min
            Sensitive to outliers. Almost never useful alone.

IQR:        Q3 - Q1 (interquartile range)
            The range of the middle 50% of the data.
            Robust to outliers. Used for box plots and outlier detection.
```

**Percentiles** divide sorted data into 100 equal parts. The 25th percentile (Q1) means 25% of values fall below this point. The 50th percentile is the median. The 75th percentile is Q3.

```text
For latency monitoring:
  P50 = median latency        (typical user experience)
  P95 = 95th percentile       (bad but not worst case)
  P99 = 99th percentile       (tail latency, often 10x the median)
```

In ML, you care about percentiles for inference latency, prediction confidence distributions, and understanding error distributions. A model with low average error but terrible P99 error might be useless for safety-critical applications.

**Sample vs population statistics.** If the values are the complete population of interest, divide by `N`. If they are a sample used to estimate population variance, the usual estimator divides by `n - 1`. This is Bessel's correction: estimating the mean from the same sample consumes one degree of freedom. Dividing by `n` in that setting biases the variance estimate downward; dividing by `n - 1` makes the variance estimator unbiased under independent sampling.

```text
Population variance: sigma^2 = (1/N) * sum((x_i - mu)^2)
Sample variance:     s^2     = (1/(n-1)) * sum((x_i - x_bar)^2)
```

In practice: if n is large (thousands of samples), the difference is negligible. If n is small (dozens of samples), it matters.

Libraries expose this choice as **degrees of freedom**. NumPy's `var` and `std` default to `ddof=0`, which computes the population-style denominator `n`; use `ddof=1` for the usual sample variance. Neither choice fixes dependence, selection bias, or a non-representative sample.

### Correlation: How Variables Move Together

Correlation measures the strength and direction of a linear relationship between two variables.

**Pearson correlation coefficient** measures linear association:

```text
r = sum((x_i - x_bar)(y_i - y_bar))
    / sqrt(sum((x_i - x_bar)^2) * sum((y_i - y_bar)^2))

r = +1:  perfect positive linear relationship
r = -1:  perfect negative linear relationship
r =  0:  no linear relationship (but there might be a nonlinear one!)

Range: [-1, 1]
```

Pearson describes linear association; computing `r` does not require normal data. Normality (more precisely, assumptions such as independent paired observations and bivariate normality) matters for familiar small-sample confidence intervals and hypothesis tests about `r`. It is sensitive to outliers, and it is undefined when either variable has zero variance. A single extreme point can drag `r` from 0.1 to 0.9.

**Spearman rank correlation** measures monotonic association:

```text
1. Replace each value with its rank (1, 2, 3, ...), assigning tied values their average rank
2. Compute Pearson correlation on the ranks

Spearman catches any monotonic relationship, not just linear.
If y = x^3, Pearson gives r < 1 but Spearman gives rho = 1.
```

**When to use each:**

```text
Pearson:    You care about the linear relationship specifically.
            Variables have nonzero variance and no dominant outliers.
            For textbook inference, check its sampling assumptions.

Spearman:   Ordinal data (rankings, ratings).
            Data is not normally distributed.
            You suspect a monotonic but not linear relationship.
            Outliers are present.
```

**The golden rule:** correlation does not imply causation. Ice cream sales and drowning deaths are correlated because both increase in summer: season is a **confounder**, a third variable affecting both. Reverse causality and selection bias can also create misleading associations. Establishing causation usually needs randomized assignment or a justified causal design, not a larger correlation.

Also, `r = 0` means no *linear* association, not no relationship. For example, symmetric data following `y = x^2` can have Pearson correlation near zero even though `y` is completely determined by `x`. Plot the data before reducing the relationship to one number.

### Covariance Matrix

The covariance between two variables measures how they vary together:

```text
Population: Cov(X, Y) = (1/N) * sum((x_i - mu_x)(y_i - mu_y))
Sample estimate:       = (1/(n-1)) * sum((x_i - x_bar)(y_i - y_bar))

Cov(X, Y) > 0:  X and Y tend to increase together
Cov(X, Y) < 0:  when X increases, Y tends to decrease
Cov(X, Y) = 0:  no linear co-movement
```

For d features, the covariance matrix C is a d x d matrix where C[i][j] = Cov(feature_i, feature_j). The diagonal entries C[i][i] are the variances of each feature.

Arrange `n` centered observations as rows of an `n x d` matrix `X_c`. Then the sample covariance matrix is

```text
C = (1 / (n - 1)) * X_c^T X_c
```

This formula explains the matrix's shape and symmetry: `X_c^T X_c` compares every feature column with every other feature column. If features are redundant or `n < d`, `C` is singular (not invertible). That is common in high-dimensional ML, not evidence that the computation failed.

```text
C = | Var(x1)      Cov(x1,x2)  Cov(x1,x3) |
    | Cov(x2,x1)  Var(x2)      Cov(x2,x3) |
    | Cov(x3,x1)  Cov(x3,x2)  Var(x3)     |

Properties:
  - Symmetric: C[i][j] = C[j][i]
  - Positive semi-definite: all eigenvalues >= 0
  - Diagonal = variances
  - Off-diagonal = covariances
```

**Connection to PCA.** PCA eigendecomposes the covariance matrix. The eigenvectors are the principal components (directions of maximum variance). The eigenvalues tell you how much variance each component captures. This is exactly what Lesson 10 covered, but now you see why the covariance matrix is the right thing to decompose: it encodes all pairwise linear relationships in your data.

**Connection to correlation.** The correlation matrix is the covariance matrix of centered variables scaled to unit standard deviation. Equivalently, `Corr(X,Y) = Cov(X,Y) / (s_X s_Y)`. It is undefined for a constant feature because that feature has standard deviation zero.

### Hypothesis Testing

Hypothesis testing is a framework for making decisions under uncertainty. You start with a claim, collect data, and determine if the data is consistent with the claim.

**The setup:**

```text
Null hypothesis (H0):        the default assumption, usually "no effect"
Alternative hypothesis (H1): what you are trying to show

Example:
  H0: Model A and Model B have the same accuracy
  H1: Model B has higher accuracy than Model A
```

Choose the hypotheses, metric, significance level, and whether the test is one- or two-sided **before** looking at results. A one-sided alternative such as "B is higher" ignores equally surprising harm in the other direction and should be used only when that choice was justified in advance.

**The p-value** is the probability of seeing data as extreme as what you observed, assuming H0 is true. It is NOT the probability that H0 is true. This is the single most common misunderstanding in statistics.

```text
p-value = P(data this extreme | H0 is true)

If p-value < alpha (typically 0.05):
    Reject H0. The result is "statistically significant."
If p-value >= alpha:
    Fail to reject H0. You do not have enough evidence.
    This does NOT mean H0 is true.
```

The p-value is calculated under a particular test model, so it is only as trustworthy as that model's assumptions. It is not an effect size, does not measure the probability that the result happened "by chance," and a threshold such as 0.05 does not turn uncertain evidence into certainty.

Two errors are possible:

```text
Reality          Decision: reject H0       Decision: do not reject H0
H0 true          Type I error (alpha)      Correct
H0 false         Correct                   Type II error (beta)
```

**Power** is `1 - beta`: the probability that the planned test rejects `H0` when a specified real effect exists. Power rises with sample size, lower noise, and larger effects. It must be defined for an effect size worth detecting; "80% power" is incomplete without that target effect and the test design.

**Confidence intervals** give a range of plausible values for a parameter:

```text
Approximate 95% confidence interval for the mean:
    x_bar +/- critical_value * (s / sqrt(n))

For unknown population variance, use a t critical value with n - 1 degrees
of freedom. The normal critical value 1.96 is a large-sample approximation.

Interpretation: if you repeated this experiment many times, 95% of the
computed intervals would contain the true mean. It does NOT mean there
is a 95% probability the true mean is in this specific interval.
```

The width of the confidence interval tells you about precision. Wide intervals mean high uncertainty. Narrow intervals mean your estimate is precise (but not necessarily accurate, if your data is biased).

A confidence interval should accompany the quantity you care about: for model comparison, report an interval for `metric_B - metric_A`, not two separate intervals and a visual overlap rule. Its validity still depends on representative data, the sampling design, and the interval method.

### The t-test

The t-test compares means. There are several flavors.

**One-sample t-test:** is the population mean different from a hypothesized value?

```text
t = (x_bar - mu_0) / (s / sqrt(n))

degrees of freedom = n - 1
```

This test assumes independent observations and an approximately normal distribution of the sample mean. With a small sample, strong skew or outliers can make the result unreliable.

**Two-sample t-test (independent):** are two group means different?

```text
t = (x_bar_1 - x_bar_2) / sqrt(s1^2/n1 + s2^2/n2)

This is Welch's t-test, which does not assume equal variances.
Always use Welch's unless you have a specific reason for equal variances.
```

Welch's test still assumes independent observations within and between groups. It compares means; it does not test whether two full distributions are identical.

**Paired t-test:** when measurements come in pairs (same model evaluated on same data splits):

```text
Compute d_i = x_i - y_i for each pair
Then run a one-sample t-test on the d_i values against mu_0 = 0
```

Pairing is useful because both models face the same examples or experimental units, so shared difficulty cancels in the difference. But ordinary k-fold scores are not independent: their training sets overlap. Treating 10 fold differences as 10 independent observations makes a naive paired t-test too confident. Prefer paired resampling of held-out examples for a fixed pair of models, or use a repeated/nested evaluation procedure and a test designed for dependent resamples. The independent unit must match how data will generalize—for example, resample patients rather than images when each patient contributes several images.

### Chi-squared Test

The chi-squared test checks if observed frequencies match expected frequencies. Useful for categorical data.

```text
chi^2 = sum((observed - expected)^2 / expected)

Example: does a language model's output distribution match the
training distribution across categories?

Category    Observed   Expected
Positive       120        100
Negative        80        100
chi^2 = (120-100)^2/100 + (80-100)^2/100 = 4 + 4 = 8

With 1 degree of freedom, chi^2 = 8 gives p < 0.005.
The difference is significant.
```

The chi-squared approximation assumes independent count observations, mutually exclusive categories, and sufficiently large expected cell counts (a common rule is at least 5 per cell). It is not appropriate for percentages that do not come with counts or for repeated observations from the same subject. For a two-way table, expected counts under independence are computed from the row and column totals; they are not chosen after seeing the result.

### A/B Testing for ML Models

First distinguish **offline paired evaluation** from an **online randomized A/B test**. Offline, two frozen models can predict the same held-out examples and be compared pairwise. Online, eligible experimental units (users, accounts, or sessions) are randomly assigned to A or B, and the outcome is a product metric measured after assignment. Randomization supports a causal claim about deployment; a comparison on a static test set does not.

```text
1. Same test set:    For an offline paired comparison, evaluate both frozen
                     models on identical, representative held-out examples.

2. Multiple metrics: Choose one primary metric for the main claim and define
                     relevant quality, latency, safety, and fairness guardrails.

3. Variance:         Match the uncertainty method to the sampling unit and
                     dependence structure, not just the number of rows.

4. Data leakage:     If the test set was repeatedly inspected during model
                     selection, it has become training feedback. Lock a final
                     test set or collect fresh evaluation data.
```

For an online experiment, define eligibility, randomization unit, primary metric, guardrail metrics, minimum useful effect, sample size, duration, and stopping rule before launch. Check assignment balance and instrumentation. Do not stop the first time `p < 0.05`; repeated peeking inflates the false-positive rate unless you use a sequential design that accounts for it. Also check interference: one user's treatment should not change another user's outcome unless the analysis models that effect.

**One offline paired-comparison procedure:**

```text
1. Predefine the target population, independent sampling unit, primary metric,
   minimum useful effect, and analysis method.
2. Finish model selection without using the locked test set.
3. Run both frozen models on the same held-out units.
4. Resample paired units (or clusters, when observations are grouped) and
   compute metric_B - metric_A in each resample.
5. Report the observed difference and its confidence interval.
6. Compare the interval with both 0 and the minimum useful effect.
7. Use fresh data if this test set has guided repeated decisions.
```

### Statistical Significance vs Practical Significance

A result can be statistically significant but practically meaningless. With enough data, even a trivial difference becomes statistically significant.

```text
Example:
  Model A accuracy: 0.9234
  Model B accuracy: 0.9237
  n = 1,000,000 test samples
  p-value = 0.001

Statistically significant? Yes.
Practically significant? A 0.03% improvement is not worth the
engineering cost of deploying a new model.
```

**Effect size** quantifies how big the difference is on either the metric's natural scale or a standardized scale:

```text
Cohen's d = (mean_1 - mean_2) / pooled_std   # independent groups

d = 0.2, 0.5, 0.8 are sometimes used as rough conventions,
but domain costs and benefits determine what is meaningful.
```

For paired data, use the distribution of within-pair differences rather than the independent-groups pooled denominator. Whenever possible, report the raw difference too: "0.3 percentage points" is easier to act on than a standardized score.

Report the estimate, a confidence interval, and the decision-relevant threshold alongside any p-value. A p-value does not tell you that an effect is real; it measures how incompatible the data are with a specified null model. The interval shows effect sizes still compatible with the data, while product costs and risks determine whether they matter.

### Multiple Comparison Problem

When you test many hypotheses, some will be "significant" by chance. If you test 20 things at alpha = 0.05, you expect 1 false positive even when nothing is real.

```text
For m independent tests under their null hypotheses:
P(at least one false positive) = 1 - (1 - alpha)^m

m = 20 tests, alpha = 0.05:
P(false positive) = 1 - 0.95^20 = 0.64

You have a 64% chance of at least one false positive.
```

**Bonferroni correction:** divide alpha by the number of tests.

```text
Adjusted alpha = alpha / m = 0.05 / 20 = 0.0025

Only reject H0 if p-value < 0.0025.
Conservative but simple. It controls the family-wise error rate even when
tests are dependent; dependence can make it more conservative.
```

In ML, this matters when you compare a model across multiple metrics, test many hyperparameter configurations, or evaluate on multiple datasets. Define the **family** of claims that belongs together before testing. Bonferroni controls the chance of any false positive in that family; when controlling the expected proportion of false discoveries is the goal, procedures such as Benjamini-Hochberg are often more powerful. Hyperparameter search followed by reporting the best validation score is selection bias, not something a final-test p-value automatically repairs.

### Bootstrap Methods

Bootstrapping estimates the sampling distribution of a statistic by resampling observed units with replacement. It avoids choosing a parametric population distribution, but it is **not assumption-free**: the observed sample must represent the target population, and the resampling scheme must preserve the data's dependence structure.

**The algorithm:**

```text
1. You have n independent sampling units
2. Draw n units WITH replacement (some units appear multiple times,
   some not at all)
3. Compute your statistic on this bootstrap sample
4. Repeat B times (typically B = 1000 to 10000)
5. The distribution of bootstrap statistics approximates the
   sampling distribution
```

**Bootstrap confidence interval (percentile method):**

```text
Sort the B bootstrap statistics
95% CI = [2.5th percentile, 97.5th percentile]
```

The percentile interval is simple, not universally reliable. It can have poor coverage for small samples, discrete metrics, rare events, or strongly biased/skewed estimators. More advanced intervals such as BCa can help, but no interval rescues an unrepresentative sample.

**Why bootstrap matters for ML:**

```text
- Test set accuracy is a point estimate. Bootstrap gives you
  confidence intervals.
- You need not assume metric distributions are normal (especially
  for AUC, F1, precision at k).
- Bootstrap supports many statistics: median, ratio of two means,
  and difference in AUC between two models, although some unstable or
  nonsmooth statistics need special methods.
- No closed-form formula needed.
```

**Bootstrap for model comparison:**

```text
1. You have predictions from Model A and Model B on the same test set
2. For each bootstrap iteration:
   a. Resample test indices with replacement
   b. Compute metric_A and metric_B on the resampled set
   c. Store diff = metric_B - metric_A
3. 95% CI for the difference:
   [2.5th percentile of diffs, 97.5th percentile of diffs]
4. Interpret the interval relative to 0 and the minimum useful effect
```

Keep each pair of model predictions together when resampling. If rows share a patient, user, document, or time block, resample those clusters rather than individual rows. For time series, use a block bootstrap or another dependence-aware method. Bootstrap is flexible, but it is not automatically more robust than a paired t-test and can fail with too few independent units.

### Parametric vs Non-parametric Tests

**Parametric tests** model data using a finite set of parameters and make assumptions about the sampling distribution:

```text
t-test:         assumes independent observations and an approximately normal
                sampling distribution of the mean; Welch allows unequal variance
ANOVA:          assumes independent errors and normally distributed residuals;
                classical ANOVA also assumes equal variances
Pearson r test: textbook inference assumes independent pairs and bivariate normality
```

**Non-parametric tests** avoid a fully specified parametric distribution, but they still have assumptions and do not always test the same claim as a t-test:

```text
Mann-Whitney U:     compares relative ranks/distributions of independent groups
Wilcoxon signed-rank: tests paired differences using ranks; assumes a
                      symmetric difference distribution for its usual interpretation
Spearman rho:       correlation on ranks (replaces Pearson)
Kruskal-Wallis:     compares multiple groups (replaces ANOVA)
```

**When to use non-parametric:**

```text
- Small sample size and data is clearly incompatible with the parametric model
- Ordinal data (ratings, rankings)
- Heavy outliers you cannot remove
- Skewed distributions
```

**When to use parametric:**

```text
- Large enough effective sample size for the relevant approximation
- Data is roughly symmetric without extreme outliers
- More statistical power (better at detecting real differences)
```

Do not choose a test from a universal cutoff such as `n < 30`. Look at the estimand, sampling unit, skew, outliers, and dependence. In ML experiments, five or ten cross-validation folds are both small **and dependent**, so switching from a t-test to Wilcoxon does not solve the core problem. Repeated runs also are not independent evidence if they reuse the same data. Design the resampling or experiment around genuinely independent units.

### Central Limit Theorem: Practical Implications

The CLT says that, under conditions such as independent identically distributed observations with finite variance, the **standardized** sample mean approaches a normal distribution as `n` grows. It is an asymptotic statement, not a guarantee for every dataset.

```text
If X_1, X_2, ..., X_n are iid with mean mu and variance sigma^2:

    (X_bar - mu) / (sigma / sqrt(n)) -> Normal(0, 1)

There is no universal cutoff such as n = 30. Required sample size depends on
skew, tails, dependence, and the accuracy the application needs.
```

**Why this matters for ML:**

```text
1. Helps justify large-sample confidence intervals for averages when the
   sampling assumptions and effective sample size are reasonable
2. Explains why averages of independent observations often fluctuate less
   than individual observations; overlapping cross-validation folds are not
   independent samples, so the basic CLT does not justify naive fold tests
3. Mini-batch gradients estimate a full-data or population gradient when
   batches are sampled appropriately; the CLT can describe their noise at
   large batch sizes, but unbiased sampling is the core requirement
4. Averaging model predictions can reduce variance when model errors are not
   perfectly correlated; the CLT alone does not guarantee ensemble gains
```

**What CLT does NOT do:**

```text
- Does NOT make your data normal. It makes the MEAN of samples normal.
- Does NOT work for heavy-tailed distributions with infinite variance
  (Cauchy distribution).
- Does NOT apply to dependent data (time series without correction).
```

### Common Statistical Mistakes in ML Papers

1. **Testing on the training set.** Produces an optimistically biased estimate of generalization and cannot reveal overfitting. Evaluate on data not used to fit the model.

2. **No confidence intervals.** Reporting a single accuracy number without uncertainty makes results unreproducible and unverifiable.

3. **Ignoring multiple comparisons.** Testing 50 configurations and reporting the best one without correction inflates false positive rates.

4. **Confusing statistical and practical significance.** A p-value of 0.001 on a 0.01% accuracy improvement is not meaningful.

5. **Using accuracy on imbalanced data.** 99% accuracy on a dataset with 99% negative class means the model learned nothing. Use precision, recall, F1, or AUC.

6. **Cherry-picking metrics.** Reporting only the metric where your model wins. Honest evaluation reports all relevant metrics.

7. **Leaking information across train/test splits.** Fitting normalization, imputation, feature selection, or vocabulary construction before splitting lets test information influence training. Fit every learned preprocessing step on the training portion only. For temporal prediction, split by time so future data cannot predict the past; for grouped data, keep each user's or patient's records in one split.

8. **Small test sets with no variance estimates.** Evaluating on 100 samples and claiming a 2% improvement without uncertainty leaves signal and noise indistinguishable.

9. **Assuming independence when data is not independent.** Medical images from the same patient, multiple sentences from the same document. Observations within a group are correlated.

10. **P-hacking.** Trying different tests, subsets, or exclusion criteria until you get p < 0.05. The result is an artifact of the search.

11. **Repeatedly evaluating on the same test set.** Every choice made after inspecting test results adapts to that set, even if gradients never touched it. Record how often it is queried, keep a locked final set, and refresh evaluation data when the benchmark has become part of the development loop.

12. **Counting dependent rows as independent evidence.** Ten thousand messages from 100 users do not provide 10,000 independent users. Split, randomize, resample, and compute uncertainty at the unit that matches the deployment claim.

## Building It

You will implement:

1. **Descriptive statistics from scratch** (mean, median, mode, standard deviation, percentiles, IQR)
2. **Correlation functions** (Pearson and Spearman, with the covariance matrix)
3. **Hypothesis tests** (one-sample t-test, two-sample t-test, chi-squared test)
4. **Bootstrap confidence intervals** (for many statistics, with an explicit resampling unit)
5. **A/B test simulator** (generate data, test, check for Type I and Type II errors)
6. **Statistical vs practical significance demo** (showing that large n makes everything "significant")

All from scratch, using only `math` and `random`. No numpy, no scipy.

```figure
f3-bootstrap-resample
```

## Key Terms

| Term | Definition |
|---|---|
| Mean | Sum of values divided by count. Sensitive to outliers. |
| Median | Middle value of sorted data. Robust to outliers. |
| Standard deviation | Square root of variance. Measures spread in original units. |
| Percentile | Value below which a given percentage of data falls. |
| IQR | Interquartile range. Q3 minus Q1. The spread of the middle 50%. |
| Pearson correlation | Measures linear association between two variables. Range [-1, 1]. |
| Spearman correlation | Measures monotonic association using ranks. |
| Covariance matrix | Matrix of pairwise covariances between all features. |
| Null hypothesis | Default assumption of no effect or no difference. |
| p-value | Probability of data this extreme given the null hypothesis is true. |
| Confidence interval | Range of plausible values for a parameter at a given confidence level. |
| t-test | Tests whether means differ significantly. Uses the t-distribution. |
| Chi-squared test | Tests whether observed frequencies differ from expected frequencies. |
| Effect size | Magnitude of a difference, independent of sample size. Cohen's d is common. |
| Bonferroni correction | Divides significance threshold by number of tests to control false positives. |
| Bootstrap | Resampling with replacement to estimate sampling distributions. |
| Type I error | False positive. Rejecting H0 when it is true. |
| Type II error | False negative. Failing to reject H0 when it is false. |
| Statistical power | Probability of correctly rejecting a false H0. Power = 1 minus Type II error rate. |
| Central limit theorem | Sample means converge to a normal distribution as sample size grows. |
| Parametric test | Assumes a specific distribution for the data (usually normal). |
| Non-parametric test | Avoids a fully specified parametric distribution but still has sampling and test-specific assumptions. Often works on ranks or signs. |
