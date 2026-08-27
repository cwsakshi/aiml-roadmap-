# __Topic 4 — Statistics__

**Phase 1 | Month 1 | The Reasoning Layer**
Subtopics: Quantifying uncertainty • Hypothesis testing • Probability distributions • Sampling • Confidence intervals • Bayesian thinking

---

## The Real Definition

Forget the textbook definition. Here's the one that matters:

> **Statistics is about one question: "Is this pattern real, or did it happen by chance?"**

Everything else — averages, distributions, hypothesis testing, p-values — is just a different way of answering that one question.

In ML:
- Is this model actually better, or did it just get lucky on the test data?
- Is this feature actually useful, or is it just noise?
- Did this product change actually improve sales, or was it a coincidence?

---

## Opening Example — Simpson's Paradox

A drug trial:

| Group | Patients | Recovery Rate |
|-------|----------|---------------|
| Drug | 100 | 70% |
| No Drug | 100 | 50% |

Looks clear — drug works. But the hidden breakdown:

| Group | Men | Men Recovery | Women | Women Recovery |
|-------|-----|--------------|-------|-----------------|
| Drug | 90 | 71% | 10 | 60% |
| No Drug | 10 | 75% | 90 | 55% |

**In both men and women separately, the drug performs WORSE than no drug.** But combined, it looks better — because the drug group happened to have mostly men, who recover faster naturally.

Clean data. Correct calculations. **Completely wrong conclusion.** This is **Simpson's Paradox** — and it's why Statistics fails not just from dirty data, but from hidden variables and wrong assumptions.

---

## Part 1 — Describing Data

### Mean, Median, Mode — Not the Same Thing

```python
import numpy as np
salaries = [30000, 32000, 31000, 35000, 33000, 29000, 200000]

mean   = np.mean(salaries)    # 55714 — average
median = np.median(salaries)  # 32000 — middle value
```
The 200,000 salary is an **outlier**, dragging the mean way up. The median (32,000) reflects the "typical" salary far better.

**Rule of thumb:**
- **Mean** — when no extreme outliers
- **Median** — when data has outliers or is skewed (income, prices)
- **Mode** — for categorical data (most common city/category)

### Standard Deviation — How Spread Out Is Your Data?
```python
class_a = [78, 82, 79, 81, 80]    # similar scores
class_b = [40, 55, 80, 95, 100]   # very different scores

np.std(class_a)  # 1.41 — low spread
np.std(class_b)  # 22.3 — high spread
```
Same mean (80) — completely different distributions.

**In ML:**
- High-std features can dominate a model → need normalisation
- High-std predictions → model is uncertain
- High-std training loss → model is unstable

### Percentiles — More Honest Than Averages
```python
response_times = [120,130,125,128,500,122,119,800,126,124]

p50 = np.percentile(response_times, 50)   # ~125.5ms
p95 = np.percentile(response_times, 95)   # ~650ms
p99 = np.percentile(response_times, 99)   # ~782ms
```
Average looks fine (~219ms) — but **1 in 100 users waits nearly a second.** The average hides this completely. This is why production monitoring tracks p50/p95/p99, not just averages (Topic 39).

---

## Part 2 — Probability Distributions

### Normal Distribution — The Bell Curve
```python
heights = np.random.normal(loc=170, scale=10, size=1000)
```
Most values cluster near the mean (170), tapering off symmetrically.

**The 68-95-99.7 Rule:**
- 68% of values within 1 std of mean
- 95% within 2 std
- 99.7% within 3 std

**An outlier is typically anything beyond 3 std from the mean:**
```python
mean = np.mean(heights); std = np.std(heights)
outliers = heights[np.abs(heights - mean) > 3 * std]
```

### Skewed Distributions — What Real Data Actually Looks Like
Real-world data (income, prices) is usually **right-skewed** — a long tail of high values. The mean gets pulled towards the tail.

```python
incomes = np.array([25000, 30000, 28000, 500000, 27000])
log_incomes = np.log(incomes)   # compresses extreme values
```
Log transformation prevents extreme values from dominating model training.

---

## Part 3 — Hypothesis Testing

### The Setup
Model A (old): 32% click rate. Model B (new): 35% click rate. Is B **actually** better, or did you just get lucky with the test users?

### The Core Idea
Start with a skeptical **null hypothesis**: "There's no real difference; whatever I see is just chance."

Calculate the **p-value**: "If the null hypothesis is true, how likely is it that I'd see this result just by chance?"

- p-value = 0.03 → only 3% chance of seeing this by random luck
- p-value = 0.60 → 60% chance this is just noise

**Standard threshold: 0.05.** p < 0.05 → "statistically significant" (probably real). p > 0.05 → could easily be chance.

```python
from scipy import stats

model_a_clicks = [...]  # 320/1000
model_b_clicks = [...]  # 350/1000

t_stat, p_value = stats.ttest_ind(model_a_clicks, model_b_clicks)
print(p_value)  # 0.03

if p_value < 0.05:
    print("Real difference — deploy Model B")
else:
    print("Could be random — don't deploy yet")
```

### The Dangerous Misuse — p-Hacking
Test 20 unrelated things (button colour, headline, font...). By pure chance alone, ~1 in 20 tests will show p < 0.05. Reporting only that one ("button colour significantly affects clicks!") is **p-hacking** — and it fools everyone, including yourself.

This happens in ML when you try 50 architectures, 100 feature combos, or keep tweaking until you get the result you want.

**Fix:** Decide what you're testing *before* testing. Apply **Bonferroni correction** — divide your threshold by the number of tests:
```python
threshold = 0.05 / 50    # = 0.001  — much stricter
# Only trust features with p < 0.001
```
The more things you test, the stricter your threshold must be.

### Statistical vs Practical Significance
- p-value = 0.001 (extremely significant)
- Improvement: 32.0% → 32.1% click rate

Statistically real. **Practically useless.** With 1M users, even a 0.1% improvement is detectable — but is it worth the engineering cost of deploying it?

> **Statistical significance tells you the result is real. It does NOT tell you the result matters.**

---

## Part 4 — Bayesian Thinking

**Classical:** "Given this data, how likely is this result by chance?"
**Bayesian:** "Given everything I already know, plus this new evidence, what should I now believe?"

Example — spam detection:
- Prior: 30% of emails are spam
- "Lottery" appears in 80% of spam, only 5% of normal emails
- After seeing "lottery" → updated belief: 87% likely spam

```python
prior_spam = 0.30
likelihood_lottery_given_spam   = 0.80
likelihood_lottery_given_normal = 0.05

numerator   = likelihood_lottery_given_spam * prior_spam
denominator = numerator + (likelihood_lottery_given_normal * (1 - prior_spam))
posterior = numerator / denominator
print(f"{posterior:.0%}")   # 87%
```
Prior knowledge + new evidence = updated belief. Used in spam filters, medical diagnosis, recommendation systems.

---

## Silent Failures in Statistics

### Failure 1 — Correlation is Not Causation
Ice cream sales and drowning rates rise together — both caused by hot weather, not each other.

In ML, correlated features don't imply causation. A model assuming causation fails in production when the hidden variable shifts.

### Failure 2 — Survivorship Bias
Studying only successful models/startups (the "survivors") biases your conclusions — you never learn from the failures that got discarded.

In ML, training only on customers who *stayed* (not those who left) biases a churn model.

### Failure 3 — Small Sample Size
```python
# Model A: 6/10 correct = 60%
# Model B: 7/10 correct = 70%
```
With only 10 users you cannot reliably tell which is better — p-value will be high, result is meaningless.

**Rule of thumb:** Need 30+ samples before trusting statistics.

---

## The Compression Insight

> **Statistics is about one thing: separating real patterns from random noise. Every tool — mean, std, p-value, distributions — is just a different way to ask "is this real or did I get lucky?"**

The most important skill isn't calculating these numbers — it's knowing **when the numbers are lying to you.**

---

## How Statistics Connects to ML

```python
from sklearn.metrics import accuracy_score
from scipy import stats

# Is my model's 85% accuracy actually meaningful, or could random guessing do this?
# Is Feature A actually predictive, or just correlated by accident?
# Did my new model actually improve performance, or just get lucky on the test set?
```

---

## Self-Check Questions (with answers)

**Q: Salary data is mostly 25k-40k but a few execs earn 500k+. Mean or median for "typical"?**
**A:** Median — the mean gets pulled heavily towards the high outliers, so it no longer represents a "typical" value.

**Q: p-value = 0.02, accuracy improved by 0.05%. Deploy?**
**A:** No — statistically real but practically meaningless; not worth the engineering/deployment cost.

**Q: You test 50 features, 3 show p < 0.05. Trust them?**
**A:** Not without correction — with 50 tests, ~2-3 are expected to show significance purely by chance. Apply Bonferroni correction (divide threshold by 50) before trusting any of them.

**Q: Statistical vs practical significance?**
**A:** Statistical significance tells you the result is real (not random chance). Practical significance tells you whether the result is big enough to actually matter/act on.

---

## One-Line Summary

> **Every statistical tool is a way to ask: "Is this real, or did I get lucky?" The more hypotheses you test, the more likely you are to find false patterns — always adjust your threshold.**
