# __Topic 2 — NumPy__

**Phase 1 | Month 1 | The Reasoning Layer**
Subtopics: Array thinking vs iteration • Vectorization • Broadcasting • Memory efficiency • Universal functions

---

## Start With The Problem

You're a doctor with **1 million patient records**, each with a blood sugar reading. You want every patient with a reading above 180 (dangerous).

**The Python way:**
```python
blood_sugar = [102, 210, 88, 175, 195, 90, 220, 143, ...]  # 1 million values

dangerous_patients = []
for reading in blood_sugar:
    if reading > 180:
        dangerous_patients.append(reading)
```
Time taken: **~45 seconds**. Unacceptable when a doctor is waiting.

**The NumPy way:**
```python
import numpy as np
blood_sugar = np.array([102, 210, 88, 175, 195, 90, 220, 143, ...])
dangerous_patients = blood_sugar[blood_sugar > 180]
```
Time taken: **~0.3 seconds**. 150x faster. One line.

---

## What Actually IS NumPy?

**Num**erical **Py**thon. A library written in **C** underneath. When you call NumPy functions, Python hands the heavy lifting to C, which blazes through millions of calculations instantly.

```python
import numpy as np   # 'np' is the universal shortcut
```

---

## The Core Thing: The Array

```python
my_list = [1, 2, 3, 4, 5]              # Python list
my_array = np.array([1, 2, 3, 4, 5])    # NumPy array
```

They look similar, but:
```python
my_list * 2     # [1,2,3,4,5,1,2,3,4,5]  ← repeats the list!
my_array * 2    # [2, 4, 6, 8, 10]        ← multiplies each element!
```
With NumPy arrays, **math applies to every element automatically.**

---

## Understanding Arrays in 1D, 2D, 3D

### 1D — a row of numbers
```python
scores = np.array([85, 90, 78, 92, 88])
print(scores.shape)  # (5,) — 5 items, one row
```

### 2D — rows and columns, like a spreadsheet
```python
marks = np.array([
    [85, 90, 78, 92],   # student 1
    [70, 88, 95, 80],   # student 2
    [60, 75, 85, 91],   # student 3
])
print(marks.shape)  # (3, 4) — 3 rows, 4 columns
```
This is exactly how ML data looks: **rows = data points, columns = features.**

### 3D — multiple tables stacked
```python
images = np.zeros(shape=(5, 28, 28, 3))   # 5 images, 28x28 pixels, RGB
print(images.shape)  # (5, 28, 28, 3)
```
Used for images, video, time series.

---

## The Most Important Operations

### Indexing and Slicing
```python
scores = np.array([85, 90, 78, 92, 88])

print(scores[0])    # 85   — first item (0-indexed)
print(scores[-1])   # 88   — last item
print(scores[1:4])  # [90, 78, 92]   — slicing: start at 1, stop before 4
```

For 2D arrays:
```python
marks = np.array([
    [85, 90, 78, 92],
    [70, 88, 95, 80],
    [60, 75, 85, 91],
])

print(marks[1])      # [70, 88, 95, 80]  — student 2's row
print(marks[0, 1])   # 90                — row 0, column 1
print(marks[:, 0])   # [85, 70, 60]      — all rows, column 0 (everyone's first exam)
```
`:` means "all"; `[:, 0]` grabs a specific feature column from your dataset.

### Maths on Whole Arrays
```python
prices = np.array([100, 200, 150, 300, 250])

discounted = prices * 0.9      # [90. 180. 135. 270. 225.]
new_prices = prices + 50       # [150 250 200 350 300]
squared    = prices ** 2       # [10000 40000 22500 90000 62500]
```

### Aggregate Functions
```python
scores = np.array([85, 90, 78, 92, 88])

np.mean(scores)   # 86.6 — average
np.max(scores)    # 92
np.min(scores)    # 78
np.sum(scores)    # 433
np.std(scores)    # standard deviation — spread
```

### Boolean Filtering — The Real Power Move
```python
blood_sugar = np.array([102, 210, 88, 175, 195, 90, 220])

condition = blood_sugar > 180
print(condition)   # [False  True False False  True False  True]

dangerous = blood_sugar[condition]
print(dangerous)   # [210 195 220]

# One line:
dangerous = blood_sugar[blood_sugar > 180]

# Combine conditions — use & and | (NOT 'and'/'or')
borderline = blood_sugar[(blood_sugar > 150) & (blood_sugar < 200)]
print(borderline)  # [175 195]
```

---

## The Shape Rule — Most Important Concept

```python
a = np.array([1, 2, 3])
print(a.shape)  # (3,)

b = np.array([[1,2,3],[4,5,6]])
print(b.shape)  # (2, 3)

c = np.zeros((4, 5))
print(c.shape)  # (4, 5)
```

**Why it matters:** ML models expect a specific input shape. `(1000, 10)` = 1000 samples, 10 features. Feed it `(10, 1000)` instead, and it either crashes or gives meaningless results.

**Habit to build:**
```python
print(my_array.shape)
print(my_array.dtype)
print(len(my_array))
```

---

## Broadcasting

NumPy automatically matches different shapes during operations:

```python
scores = np.array([[80,90,70,85],[60,75,80,90],[95,88,72,68]])  # (3,4)
bonus  = np.array([5, 10, 0, 5])                                  # (4,)

result = scores + bonus    # bonus is "broadcast" across every row
```

**The danger:**
```python
wrong_bonus = np.array([5, 10, 0])   # shape (3,) instead of (4,)
result = scores + wrong_bonus         # ERROR — shapes don't match
```
Sometimes you get an error; sometimes NumPy reshapes in a way you didn't intend and gives a wrong answer silently. **Always check `.shape`.**

---

## Silent Failures in NumPy

### Failure 1 — Mixed Types Silently Converted
```python
mixed = np.array([1, 2, "three", 4])
print(mixed)         # ['1' '2' 'three' '4']
print(mixed.dtype)   # <U21 — everything became text!
print(mixed + 1)     # ERROR — can't add number to text
```
**Fix:** Always check `.dtype` right after creating an array.

### Failure 2 — Integer Division Giving Wrong Answers
```python
scores = np.array([85, 90, 78], dtype=int)
result = scores // 100   # // is integer (floor) division
print(result)             # [0 0 0] ← completely wrong, no error!
```
**Fix:** Use `/` for regular division, not `//`. Sanity-check a few outputs.

### Failure 3 — Views vs Copies (the sneakiest one)
```python
original = np.array([1, 2, 3, 4, 5])
sliced = original[1:4]     # NOT a copy — it's a VIEW
sliced[0] = 999
print(original)             # [1, 999, 3, 4, 5] ← original changed!
```
This is the **opposite** of Python lists (where slicing gives a real copy).

**ML danger:**
```python
training_data = np.array([...])
sample = training_data[0:100]   # you think it's a sample
sample = sample * 2              # training_data's first 100 rows are now doubled!
```
**Fix:** `sample = training_data[0:100].copy()` whenever you want independence from the original.

### Failure 4 — Wrong Axis Direction
```python
marks = np.array([
    [85, 90, 78],   # student 1
    [70, 88, 95],   # student 2
    [60, 75, 85],   # student 3
])

np.mean(marks)            # 80.67 — average of everything
np.mean(marks, axis=1)    # [84.33, 84.33, 73.33] — per student (collapse columns)
np.mean(marks, axis=0)    # [71.67, 84.33, 86.00] — per exam (collapse rows)
```
`axis=0` → per-column result. `axis=1` → per-row result. Getting this backwards gives a perfectly calculated but **meaningless** number — no warning.

---

## The Compression Insight

> **NumPy replaces loops with operations on whole blocks of data. Once you stop thinking "do this one item at a time" and start thinking "do this to the entire block," every ML operation becomes simple and fast.**

Every time you write a loop over data in ML — stop and ask: "can NumPy do this in one operation?" The answer is almost always yes.

---

## How NumPy Connects to ML

- **Pandas** is built on top of NumPy arrays
- **Scikit-learn** takes NumPy arrays as input
- **PyTorch tensors** are essentially NumPy arrays with GPU support
- Every dataset you work with is stored as a NumPy array underneath

```python
X_train = np.array(...)   # training features
y_train = np.array(...)   # labels
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

---

## Self-Check Questions (with answers)

**Q: Get values above 25 from `data = np.array([10,20,30,40,50])` in one line.**
**A:** `data[data > 25]`

**Q: What's the difference between `data[0:3]` and `data[0:3].copy()`?**
**A:** The first is a *view* — modifying it changes the original array. The second is an independent copy — modifying it leaves the original untouched.

**Q: A 2D array has shape `(100, 5)`. What does it represent in ML terms?**
**A:** 100 data points (samples/rows), each with 5 features (columns) — e.g. 100 patients, each with 5 health measurements.

---

## One-Line Summary

> **NumPy replaces loops with whole-block operations. Shape is everything. Always `.copy()` when you don't want to touch the original.**
