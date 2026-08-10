# __Topic 5 — Linear Algebra__

**Phase 1 | Month 1 | The Reasoning Layer**
Subtopics: Geometric intuition • Matrix operations • Vector spaces • Eigenvalues/eigenvectors • SVD • ML applications

---

## Start With The Real Question

Your brain understands "cat." A computer understands only numbers. How do you represent the *meaning* of "cat" as numbers?

You could assign random numbers: cat=7, dog=3, kitten=941. But then "cat" and "kitten" are far apart (7 vs 941) even though they're closely related — the numbers carry no meaning.

**The solution: don't use one number — use many numbers together. A vector.**

```
cat    = [0.9, 0.8, 0.1, 0.7]
kitten = [0.8, 0.9, 0.1, 0.6]
dog    = [0.8, 0.7, 0.1, 0.5]
car    = [0.1, 0.0, 0.9, 0.2]
```
Now cat and kitten are close; cat and car are far apart. **This is a vector — and it's why linear algebra is the language of ML.**

---

## What is a Vector?

A list of numbers representing something:
```python
import numpy as np

cat = np.array([0.9, 0.8, 0.1, 0.7])
house = np.array([3, 2, 1500, 250000])      # bedrooms, bathrooms, sqft, price
patient = np.array([45, 72, 120, 98.6, 0])  # age, weight, BP, temp, diabetic
```
Every data point in ML is a vector. Every row in a Pandas DataFrame is a vector.

## What is a Matrix?

A collection of vectors stacked together — a table of numbers:
```python
patients = np.array([
    [45, 72, 120],   # patient 1
    [31, 65, 110],   # patient 2
    [58, 80, 140],   # patient 3
    [27, 55, 100],   # patient 4
])
print(patients.shape)  # (4, 3) — 4 vectors, length 3 each
```
Your entire training dataset is a matrix.

---

## The Geometric Intuition

A vector like `[3, 2]` is a **point in space** (or arrow pointing to it):
```
y
4 |
3 |
2 |          • (3,2)
1 |        ↗
0 |──────────── x
  0  1  2  3  4
```

**Similar things are close together in space; different things are far apart.**
```
y
4 |    • kitten(1,4)
3 |  • cat(2,3)
2 |          • dog(3,2)
1 |
0 |──────────────── x
                  • car(8,0.5)
```
Real embeddings have hundreds/thousands of dimensions — same principle, just unvisualisable directly.

---

## Vector Operations

### Vector Addition
```python
cat    = np.array([0.9, 0.8, 0.1])
kitten = np.array([0.8, 0.9, 0.1])
average = (cat + kitten) / 2   # [0.85, 0.85, 0.10] — lands between them
```

**Famous ML example:** `king - man + woman ≈ queen` in word-embedding space. The vectors encoded gender and royalty mathematically — the model learned this purely from patterns in language, never programmed explicitly. This is why embeddings work.

### Dot Product — Measuring Similarity (the MOST important op in ML)
```python
cat    = np.array([0.9, 0.8, 0.1, 0.7])
kitten = np.array([0.8, 0.9, 0.1, 0.6])
car    = np.array([0.1, 0.0, 0.9, 0.2])

np.dot(cat, kitten)  # 1.28 — high similarity
np.dot(cat, car)     # 0.28 — low similarity
```
High dot product = similar meaning. This single operation powers:
- Search engines
- Recommendation systems
- RAG systems (finding relevant docs for an LLM)
- Attention in Transformers

### Matrix Multiplication — The Engine of Neural Networks
```python
patient = np.array([45, 72, 120])             # input: age, weight, BP

weights = np.array([
    [0.2, 0.5, 0.1],   # neuron 1
    [0.3, 0.1, 0.8],   # neuron 2
    [0.6, 0.2, 0.3],   # neuron 3
    [0.1, 0.9, 0.4],   # neuron 4
])

output = np.dot(weights, patient)   # [29.4, 110.7, 75.6, 113.4]
```
**That's a neural network layer. That's it.** Millions of parameters = very large matrices being multiplied repeatedly. GPUs exist specifically because they do matrix multiplication in massive parallel — CPUs do it one at a time.

**The Shape Rule:**
```
(m × n) · (n × p) = (m × p)
```
Inner dimensions must match.
```python
A = np.array([[1,2,3],[4,5,6]])    # (2,3)
B = np.array([[1,2],[3,4],[5,6]])  # (3,2)
np.dot(A, B)   # works: (2,3)·(3,2) = (2,2)

C = np.array([[1,2],[3,4]])  # (2,2)
np.dot(A, C)   # ERROR: inner dims 3≠2
```
**Fix for mismatches:** transpose. `(32,64).T → (64,32)` so it can multiply against `(100,64)` → result `(100,32)`.

---

## Three Concepts That Actually Matter for ML

### Eigenvalues & Eigenvectors
Multiplying most vectors by a matrix changes their direction. **Eigenvectors** are special — they only get *stretched*, never rotated. The stretch factor is the **eigenvalue**.

```
Matrix × [1,1] → [3, 3]   (same direction, scaled by 3 → eigenvalue = 3)
```

**Why it matters:** PCA (Topic 12) finds the directions of maximum variance in your data — those directions ARE the eigenvectors; eigenvalues tell you how important each is.

```python
from sklearn.decomposition import PCA
data = np.random.randn(1000, 50)        # 1000 samples, 50 features
pca = PCA(n_components=5)
reduced = pca.fit_transform(data)        # (1000, 5) — 50 → 5 dims, keeping key patterns
print(pca.explained_variance_ratio_)
```

### SVD — Singular Value Decomposition
Any matrix splits into three simpler ones:
```
Original Matrix = U × Σ × V^T
```
- **U** — rotate one way
- **Σ** — stretch (singular values = importance of each direction)
- **V^T** — rotate the other way

Small singular values = unimportant info → safe to discard. Used for Netflix-style recommendation patterns, image compression, dimensionality reduction.

```python
ratings = np.array([[5,4,1,1],[4,5,1,0],[1,0,4,5],[0,1,5,4],[1,0,4,4]])
U, sigma, Vt = np.linalg.svd(ratings)
print(sigma)  # [9.52, 5.28, 0.71, 0.44] — first two dominate

k = 2
compressed = U[:,:k] @ np.diag(sigma[:k]) @ Vt[:k,:]   # compressed reconstruction
```

### Linear Transformations
Every matrix multiplication transforms space. Neural network layers learn which transformation makes data **separable** — turning a tangled mess into something a simple line can classify.

---

## Silent Failures in Linear Algebra

### Failure 1 — Ill-Conditioned Matrices
```python
good_matrix = np.array([[2, 1], [1, 3]])
bad_matrix  = np.array([[1, 1], [1, 1.0001]])   # nearly linearly dependent

solution = np.linalg.solve(bad_matrix, np.array([1,2]))
# wildly inaccurate due to numerical instability
```
In ML, highly correlated features (multicollinearity) make your data matrix ill-conditioned — weights become numerically unstable.

**Fix:** Regularisation (Ridge/Lasso) — Topic 7.

### Failure 2 — Curse of Dimensionality
In 2D, 10 points are reasonably spread out. In 100D, those same 10 points are impossibly sparse — everything is "far" from everything else, and "nearest neighbour" loses its meaning.

```python
points_2d   = np.random.randn(100, 2)
points_1000d = np.random.randn(100, 1000)
# distances in 2D: big spread, meaningful
# distances in 1000D: tiny spread, meaningless
```
**Fix:** Dimensionality reduction (PCA, UMAP) before similarity search.

### Failure 3 — Shape Mismatches
Covered above — always print `.shape`. Daily activity in deep learning debugging.

---

## The Compression Insight

> **Linear algebra gives ML its language. Vectors represent things. Matrices transform things. Dot products measure similarity. Everything in ML — from simple regression to GPT-4 — is vectors and matrices being multiplied, transformed, and compared.**

---

## How It All Connects

```
Words → vectors (embeddings)        — Topic 23
Vectors stored → vector databases   — Topic 24
Similarity via dot product → search — Topic 24, 28
Matrix multiplication → neural nets — Topic 17, 18
Eigenvectors → PCA                  — Topic 12
SVD → recommendations, compression  — Topic 45
```

---

## Self-Check Questions (with answers)

**Q: What is a vector and why represent data as vectors in ML?**
**A:** A list of numbers representing a data point (patient, house, word, image). Models can only do math on numbers, so any kind of data must be converted into vectors so the model can compute with it.

**Q: What does a high dot product tell you? Give an ML example.**
**A:** High similarity between two vectors. Used in semantic search / RAG: a query vector is compared via dot product against document vectors to find the most relevant matches.

**Q: Input shape `(100, 64)`, weight matrix shape `(32, 64)` — can you multiply? Fix?**
**A:** Not directly — inner dimensions (64 vs 32) don't align. Fix: transpose the weight matrix to `(64, 32)`, then `(100,64)·(64,32) = (100,32)`.

**Q: 200 correlated features (e.g. BP & heart rate move together). Problem + fix?**
**A:** Multicollinearity → ill-conditioned matrix → unstable, unreliable weights. Fix: Ridge regularisation, or remove/combine correlated features.

---

## One-Line Summary

> **Vectors represent things. Matrices transform things. Dot products measure similarity. Once you see this, every ML paper and framework becomes readable — they're all just describing operations on vectors and matrices.**
