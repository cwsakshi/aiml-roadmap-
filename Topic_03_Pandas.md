# __Topic 3 — Pandas__

**Phase 1 | Month 1 | The Reasoning Layer**
Subtopics: DataFrame operations • Data manipulation • Performance optimization • Real-world data cleaning • GroupBy & merge

---

## Start With The Problem

A real Excel file — 10,000 rows of customer data:

| Name | Age | City | Purchase | Joined |
|------|-----|------|----------|--------|
| Rahul | 25 | Mumbai | 1500 | 2021-03-15 |
| Priya | 31 | Delhi | null | 2020-07-22 |
| Amit | 17 | Mumbai | 800 | 2022-01-10 |

Real-world problems:
- Missing values (null)
- Invalid data (age 17 = minor, if that's not allowed)
- Dates stored as text, not real dates
- Inconsistent text — "Mumbai", "mumbai", "MUMBAI"
- Negative purchase values

**This cleanup takes ~80% of real ML work.** Pandas is built for exactly this.

---

## What is Pandas?

Built on top of NumPy. Designed for **structured data** — think Excel inside Python, but far more powerful.

```python
import pandas as pd
```

Two main objects:
- **Series** — one column of data
- **DataFrame** — the full table

---

## The Series — One Column

```python
ages = pd.Series([25, 31, 17, 45, 28])
print(ages)
# 0    25
# 1    31
# 2    17
# 3    45
# 4    28

ages * 2     # doubles every age
ages > 18    # True/False for each
ages.mean()  # 29.2
```
The numbers on the left (0,1,2,3,4) are the **index** — like row numbers.

---

## The DataFrame — The Full Table

```python
data = {
    "name":     ["Rahul", "Priya", "Amit", "Sara"],
    "age":      [25, 31, 17, 45],
    "city":     ["Mumbai", "Delhi", "Mumbai", "Delhi"],
    "purchase": [1500, None, 800, 2200]
}
df = pd.DataFrame(data)
```
```
    name  age    city  purchase
0  Rahul   25  Mumbai    1500.0
1  Priya   31   Delhi       NaN
2   Amit   17  Mumbai     800.0
3   Sara   45   Delhi    2200.0
```
`NaN` = "Not a Number" = Pandas' way of marking a missing value.

---

## Loading Real Data : Your First 5 Moves, Every Time

```python
df = pd.read_csv("customers.csv")

df.shape       # (10000, 8) — rows, columns
df.head()      # first 5 rows
df.tail()      # last 5 rows
df.info()      # column names, types, missing counts
df.describe()  # mean/min/max stats per column
df.dtypes      # data type per column (bonus 6th check)
```
**Look at your data first. Always. Before any ML, before any cleaning.**

---

## Core Operations

### 1. Selecting Columns
```python
ages = df["age"]                       # Series
subset = df[["name", "age", "city"]]   # DataFrame — note double brackets!
```

### 2. Filtering Rows
```python
adults = df[df["age"] >= 18]
mumbai = df[df["city"] == "Mumbai"]

filtered = df[
    (df["age"] >= 18) &
    (df["city"] == "Mumbai") &
    (df["purchase"] > 0)
]
```
`&` = AND, `|` = OR, each condition in its own parentheses.

### 3. Handling Missing Values
```python
df.isnull().sum()    # count missing per column
```

**Three choices — a human judgment call, not automatic:**

```python
# Choice 1 — Drop rows with missing values
df_clean = df.dropna()
# Use when missing data is rare and you have plenty of data.

# Choice 2 — Fill with a fixed value
df["purchase"] = df["purchase"].fillna(0)
# Use when missing genuinely means "no purchase happened."

# Choice 3 — Fill with the average/median
average_purchase = df["purchase"].mean()
df["purchase"] = df["purchase"].fillna(average_purchase)
# Use when missing is random and you want to preserve the distribution.
```
This is Law 5 in action: humans must decide what missing data *means*; Pandas just gives the tools.

### 4. Creating New Columns (Feature Engineering)
```python
df["is_adult"] = df["age"] >= 18
df["discounted"] = df["purchase"] * 0.9

df["category"] = "low"
df.loc[df["purchase"] > 1000, "category"] = "medium"
df.loc[df["purchase"] > 2000, "category"] = "high"
```

### 5. GroupBy — Summarising Groups
```python
city_stats = df.groupby("city")["purchase"].mean()
# city
# Delhi     2200.0
# Mumbai    1150.0

city_stats = df.groupby("city")["purchase"].agg(["mean", "sum", "count"])
```
One line, no loops — groups all rows by category and aggregates.

### 6. Merging DataFrames (like SQL JOIN)
```python
customers = pd.DataFrame({"customer_id":[1,2,3], "name":["Rahul","Priya","Amit"]})
orders    = pd.DataFrame({"customer_id":[1,1,2], "amount":[1500,800,2200]})

combined = pd.merge(customers, orders, on="customer_id")
#    customer_id   name  amount
# 0            1  Rahul    1500
# 1            1  Rahul     800
# 2            2  Priya    2200
```
Amit disappears — no matching order. (See Silent Failure 3 below.)

---

## A Realistic Cleaning Pipeline

```python
import pandas as pd

df = pd.read_csv("customers.csv")

# Step 1 — Always look first
print(df.shape); print(df.info()); print(df.describe())

# Step 2 — Remove duplicates
df = df.drop_duplicates()

# Step 3 — Handle missing values
df["purchase"] = df["purchase"].fillna(df["purchase"].median())
df = df.dropna(subset=["name", "age"])

# Step 4 — Fix data types
df["age"] = df["age"].astype(int)
df["joined"] = pd.to_datetime(df["joined"])   # text → real date

# Step 5 — Remove invalid data
df = df[df["age"] >= 18]
df = df[df["purchase"] >= 0]

# Step 6 — Fix inconsistent text
df["city"] = df["city"].str.strip().str.title()   # remove spaces, consistent case

# Step 7 — Check result
print(df.shape)
print(df.isnull().sum())
```

---

## Silent Failures in Pandas

### Failure 1 — SettingWithCopyWarning
```python
adults = df[df["age"] >= 18]
adults["category"] = "adult"    # ⚠️ might not actually save!
```
**Fix:**
```python
adults = df[df["age"] >= 18].copy()
adults["category"] = "adult"     # now reliably works
```

### Failure 2 — Chained Indexing
```python
df["purchase"][0] = 9999    # might not update the original

df.loc[0, "purchase"] = 9999   # SAFE — always works
```

### Failure 3 — Silent Data Loss on Merge
```python
customers = pd.DataFrame({"id":[1,2,3], "name":["A","B","C"]})
orders    = pd.DataFrame({"id":[1,2],   "amount":[100,200]})

result = pd.merge(customers, orders, on="id")
# Only customers 1 and 2 — customer 3 silently disappeared (default = inner join)!
```
If you train a model on `result`, you've unknowingly excluded customers with no purchase history — and your model will perform badly on new customers like that.

**Fix:**
```python
result = pd.merge(customers, orders, on="id", how="left")   # keep ALL customers
```

### Failure 4 — `.apply()` Being Dangerously Slow
```python
df["name"] = df["name"].apply(lambda x: x.strip().title())   # loops in Python — slow!
```
**Fix — vectorised string ops, ~50x faster:**
```python
df["name"] = df["name"].str.strip().str.title()
```

---

## The Compression Insight

> **Pandas is about thinking in columns, not rows. Almost everything you want to do — filter, clean, calculate, summarise — can be done on whole columns at once. The moment you write a loop over rows in Pandas, you're doing it wrong.**

The 3 patterns covering 90% of real data work:
1. **Filter rows** — `df[condition]`
2. **Transform columns** — `df["col"] = operation`
3. **Summarise groups** — `df.groupby("col").agg()`

---

## How Pandas Connects to ML

```python
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("customers.csv")
# ... cleaning steps ...

X = df[["age", "purchase", "days_since_joined"]]   # features
y = df["churned"]                                   # target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model.fit(X_train, y_train)
```

---

## Self-Check Questions (with answers)

**Q: First 5 things you check on a new dataset?**
**A:** `.shape`, `.head()`, `.tail()`, `.describe()`, `.info()` (bonus: `.dtypes`).

**Q: What's wrong here?**
```python
high_spenders = df[df["purchase"] > 1000]
high_spenders["vip"] = True
```
**A:** Filtering without `.copy()` risks the SettingWithCopyWarning — the new column may silently fail to save. Fix: `df[df["purchase"]>1000].copy()`.

**Q: Fix inconsistent capitalisation/spacing in 50,000 names in one line.**
**A:** `df["name"] = df["name"].str.strip().str.title()`

**Q: Difference between `dropna()` and `fillna()`?**
**A:** `dropna()` removes rows containing nulls; `fillna()` fills them in (with 0, mean, median, or any sensible value) — the choice depends on what makes sense for the data.

---

## One-Line Summary

> **Pandas is about thinking in columns, not rows. Filter → Transform → GroupBy covers 90% of real data work. Always `.copy()` after filtering before assigning new columns.**
