# __Topic 7 — Linear Regression (Deep Dive — Compression Anchor ⚓)__

**Phase 1 | Month 2 | Classical ML**
Subtopics: Mathematical foundations • Assumptions & violations • Failure modes • Cost functions • Regularization (Ridge/Lasso) • Residual analysis

> **This is marked as the Compression Anchor on the roadmap — spend the most time here. Understand this deeply, and every other classical ML algorithm becomes a variation of it.**

---

## Start With The Real Problem:

A real estate company wants to predict house prices from historical data:

| Size (sqft) | Price (₹ lakhs) |
|-------------|-----------------|
| 1000 | 50 |
| 1500 | 65 |
| 2000 | 80 |
| 2500 | 95 |
| 3000 | 110 |

Business question: **"A new house is 1800 sqft. What should we price it at?"**

---

## Part 1 — The Equation:

```
ŷ = w₁x + w₀
```
- **ŷ** (y-hat) = predicted value
- **x** = input feature (house size)
- **w₁** = weight/slope
- **w₀** = bias/intercept

After training: `ŷ = 0.03 × size + 20`

Prediction for 1800 sqft: `ŷ = 0.03×1800 + 20 = 74 lakhs`

The real question: **how did the model find w₁=0.03 and w₀=20?**

---

## Part 2 — The Cost Function — Measuring How Wrong You Are

Model starts with random weights, e.g. w₁=0.01, w₀=10. Prediction for 1000 sqft: `0.01×1000+10 = 20 lakhs`. Actual: 50 lakhs. 30 lakh error.

**Mean Squared Error (MSE):**
```python
import numpy as np

actual    = np.array([50, 65, 80, 95, 110])
predicted = np.array([20, 25, 30, 35, 40])

errors  = actual - predicted        # [30, 40, 50, 60, 70]
squared = errors ** 2               # [900, 1600, 2500, 3600, 4900]
mse     = np.mean(squared)          # 2700 — very high error
```

**Why squared errors, not just regular errors?**
1. Squaring makes all errors positive — they don't cancel out
2. Squaring penalises large errors more heavily — a 30-lakh error is 9× worse than a 10-lakh error, not just 3×
3. Squaring makes the math smooth and clean for calculus (easy to find the minimum)

---

## Part 3 — Gradient Descent Finds the Best Weights

MSE plotted against weight values forms a bowl:
```
MSE
 │  \         /
 │   \       /
 │    \     /
 │     \   /
 │      \_/   ← minimum MSE (best weights)
 └─────────────── weight value
```

```python
X = np.array([1000, 1500, 2000, 2500, 3000])
y = np.array([50,   65,   80,   95,   110])

w1 = 0.0
w0 = 0.0
learning_rate = 0.000001
epochs = 1000

for epoch in range(epochs):
    predictions = w1 * X + w0          # Step 1 — forward pass

    errors = predictions - y           # Step 2 — error
    mse = np.mean(errors ** 2)

    grad_w1 = np.mean(2 * errors * X)  # Step 3 — gradients (calculus)
    grad_w0 = np.mean(2 * errors)

    w1 = w1 - learning_rate * grad_w1  # Step 4 — update weights
    w0 = w0 - learning_rate * grad_w0

print(f"Final: w1={w1:.4f}, w0={w0:.2f}")
# Final: w1=0.0300, w0=20.00
```
```
Epoch 0:   MSE=6710.00, w1=0.0001, w0=0.07
Epoch 100: MSE=842.30,  w1=0.0089, w0=8.21
Epoch 500: MSE=12.30,   w1=0.0267, w0=18.90
Epoch 900: MSE=0.42,    w1=0.0299, w0=19.94
Final:     w1=0.0300,   w0=20.00
```
The model found the correct weights by itself through gradient descent — machine learning happening before your eyes.

---

## Part 4 — Multiple Features

```python
from sklearn.linear_model import LinearRegression

# Features: size, bedrooms, age_of_house, distance_from_city
X = np.array([
    [1000, 2, 10, 5],
    [1500, 3,  5, 3],
    [2000, 4,  2, 8],
    [2500, 3, 15, 2],
    [3000, 5,  1, 1],
])
y = np.array([50, 65, 80, 95, 110])

model = LinearRegression()
model.fit(X, y)

print(model.coef_)       # one weight per feature
print(model.intercept_)  # base price

new_house = np.array([[1800, 3, 7, 4]])
prediction = model.predict(new_house)
```
Equation: `price = w1·size + w2·bedrooms + w3·age + w4·distance + w0`. Larger weight = more important feature.

---

## Part 5 — The 5 Assumptions — Where It Silently Fails

### Assumption 1: Linearity
The relationship between features and target must be linear. If you fit Linear Regression to curved data (e.g. `y = x²`), the line trains "successfully" but is **terrible at the extremes**, with no error thrown.

**Fix:** Plot your data first. Use polynomial features or tree-based models for curved relationships.

### Assumption 2: No Multicollinearity
Features shouldn't be highly correlated with each other.

```python
# BAD — size_sqft and size_sqm measure the same thing (~99.9% correlated)
```
The model gets confused over which feature deserves credit — weights become huge and opposite, cancelling each other out, and mathematically unstable (any tiny data change → wildly different weights).

```python
correlation_matrix = data.corr()
# If correlation > 0.8 between two features — remove one
```

### Assumption 3: Homoscedasticity
Error should be consistent across all prediction ranges.
```
GOOD — consistent errors:          BAD — growing errors (heteroscedasticity):
× ×  ×  ×  ×                        ×
 ×  ×  ×  ×  ×                        ×  ×
×   ×  ×  ×  ×                          ×   × ×
(errors same size everywhere)       (errors grow with prediction size)
```
**Fix:** Plot residuals (actual − predicted) vs predicted. Funnel shape = heteroscedasticity. Apply log transform to the target.

### Assumption 4: No Outliers
Squared errors make Linear Regression extremely sensitive to outliers.
```python
# Without outlier: price = 0.030 × size + 20   ← correct
# With outlier:    price = 0.089 × size + 71   ← completely distorted
```
One 500-lakh outlier has error=450, squared=202,500 — the model distorts itself trying to reduce this one huge term, at the cost of accuracy everywhere else.

**Fix:**
```python
Q1, Q3 = np.percentile(y, 25), np.percentile(y, 75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
mask = (y >= lower) & (y <= upper)
X_clean, y_clean = X[mask], y[mask]
```
Or use **Huber Loss**, less sensitive to outliers than MSE.

### Assumption 5: No Data Leakage
The most dangerous silent failure in **all of ML**, not just regression.
```python
# Predicting loan default
# "collection_calls" only happens AFTER someone defaults — using it = cheating
model.fit(X_train, y_train)
# Accuracy: 99% — looks amazing!
# Deploy: collection_calls unavailable for new applications
# Real accuracy: 60% — disaster
```
**Detection:**
```python
correlations = X.corrwith(y)
# Any feature with correlation > 0.95 with target is suspicious
# Ask: "Would I actually HAVE this information at prediction time?"
```

---

## Part 6 — Regularisation — Preventing Overfitting

**Overfitting** = model memorises training data instead of learning general patterns. Symptom: huge weight values.

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso

model = LinearRegression()
model.fit(X_train, y_train)
print(model.coef_)
# [ 847.3  -592.1   334.7  -891.2 ...]  ← huge weights, memorising noise
```

**Ridge (L2):**
```python
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
print(ridge.coef_)
# [12.3  -8.1   6.4  -11.2 ...]  ← much smaller, more general
```
```
Cost = MSE + α × (sum of all weights²)
```
Penalises large weights — model can't go to extremes.

**Lasso (L1):**
```python
lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
print(lasso.coef_)
# [9.2   0.0   5.1   0.0 ...]  ← some weights exactly zero!
```
Lasso does **automatic feature selection** — pushes unimportant weights to exactly zero.

| Situation | Use |
|---|---|
| All features probably useful | Ridge |
| Many features, want auto-selection | Lasso |
| Not sure | Try both |
| Many correlated features | Ridge |

---

## Part 7 — Evaluating Your Model

```python
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, predictions))   # avg error in lakhs
r2 = r2_score(y_test, predictions)                          # 0=useless, 1=perfect
```

**The most common mistake — evaluating on training data:**
```python
# WRONG
predictions = model.predict(X_train)
r2 = r2_score(y_train, predictions)   # 0.99 — looks perfect, but is cheating

# RIGHT
predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)    # 0.73 — honest, real performance
```
Evaluating on training data is like studying with the answer key, then claiming you're brilliant.

---

## The Compression Insight

> **Linear Regression is the foundation of all ML. Every algorithm you'll learn next answers one of its limitations:**
> - Non-linear data → Decision Trees, Neural Networks
> - Too many features → Lasso, PCA
> - Unstable weights → Ridge, standardisation
> - Classification needed → Logistic Regression
> - Better accuracy → Gradient Boosting

---

## How It Connects Forward

```
Linear Regression
├── Add sigmoid function     → Logistic Regression (Topic 8)
├── Add decision boundaries  → Decision Trees (Topic 9)
├── Add many trees together  → Random Forest (Topic 10)
├── Add sequential boosting  → Gradient Boosting (Topic 11)
└── Add many layers          → Neural Networks (Topic 17)
```

---

## Self-Check Questions (with answers)

**Q: Training R²=0.97, Test R²=0.41. What's happening + fixes?**
**A:** Overfitting — model memorised training data instead of generalising. Fixes: add regularisation (Ridge/Lasso), get more training data, reduce model complexity/feature count.

**Q: Dataset has `height_cm` and `height_inches` (same measurement, two units). Problem + detection?**
**A:** Multicollinearity — the model can't decide which feature deserves the weight, causing unstable/huge opposite-sign coefficients. Detect via `.corr()` — correlation near 1.0 between the two; remove one feature.

**Q: A feature is `final_grade_given` (the actual grade) when predicting exam scores; 99% accuracy. Trust it?**
**A:** No — this is data leakage. The feature wouldn't be available at real prediction time (it's essentially the answer). Training accuracy looks perfect but production performance will collapse.

**Q: When choose Lasso over Ridge? Example?**
**A:** When you have many features and want automatic feature selection (Lasso can zero-out useless ones). E.g., a dataset with 200 sensor readings where only a handful are actually predictive — Lasso will drop the irrelevant ones to exactly zero weight.

---

## One-Line Summary

> **Linear Regression is the foundation. Every other algorithm fixes one of its limitations: non-linearity → Trees/NNs, too many features → Lasso/PCA, instability → Ridge, classification → Logistic Regression, more accuracy → Gradient Boosting.**
