# __Topic 6 :— Calculus__

**Phase 1 | Month 1 | The Reasoning Layer**
Subtopics: Derivatives & partial derivatives • Chain rule (backprop foundation) • Gradient intuition • Optimization fundamentals • Integrals for probability

---

## --The Core Question__

A neural network has millions of weights. When the output is wrong, it can't just guess:
- Which of those millions of weights caused the error?
- Should each one increase or decrease?
- By how much?

> **Calculus tells you — for any weight in your model — if you increase it slightly, does the error get better or worse? And by how much?**

Everything else (derivatives, gradients, chain rule, backpropagation) is machinery to answer this one question efficiently for millions of weights simultaneously.

---

## Part 1 — Derivatives — The Foundation

### What is a Derivative?

It measures **how much output changes when input changes slightly** — the rate of change.

Driving analogy: derivative of position w.r.t. time = speed.

In ML: **the derivative of error with respect to a weight tells you — if I change this weight slightly, how much does error change?**

### Visualising It — The Slope

```
Error
  │
8 │  \
6 │   \         /\
4 │    \       /  \
2 │     \     /    \
0 │      \___/      \___
  └─────────────────────── Weight value
```
- Positive slope → error increases as weight increases → **decrease** the weight
- Negative slope → error decreases as weight increases → **increase** the weight
- Zero slope → at the bottom (optimal weight)

### Calculating a Derivative — The Intuition

```python
def error(weight):
    return weight ** 2   # minimum at weight=0

weight = 3.0
tiny = 0.0001

change_in_error  = error(weight + tiny) - error(weight)
change_in_weight = tiny
derivative = change_in_error / change_in_weight
print(derivative)   # ≈ 6.0
```
At weight=3, derivative=6 → increasing weight increases error → **decrease** the weight.
At weight=-2, derivative=-4 → increasing weight decreases error → **increase** the weight.

This is how the model knows which direction to move every weight.

---

## Part 2 — Gradient Descent

```python
weight = 10.0
learning_rate = 0.1

for step in range(100):
    derivative = 2 * weight       # derivative of weight²
    weight = weight - learning_rate * derivative
    print(f"Step {step}: weight={weight:.4f}, error={weight**2:.4f}")
```
```
Step 0:  weight=8.0000,  error=64.0000
Step 1:  weight=6.4000,  error=40.9600
...
Step 50: weight=0.0001,  error=0.0000
```
Weight moves towards zero (minimum error) step by step. **This is literally how every neural network learns.**

### Learning Rate — The Most Important Hyperparameter

**Too large → overshooting/diverging:**
```python
learning_rate = 2.0
# weight=10.00 → -30.00 → 90.00 → -270.00  ← diverging! error gets WORSE
```
**Too small → painfully slow** (millions of steps, weeks of training)
**Just right** (e.g. 0.1, or commonly start at 0.001 and adjust) → smooth convergence in reasonable time.

---

## Part 3 — Partial Derivatives — Multiple Weights

Real networks have millions of weights — each needs its own derivative, called a **partial derivative**.

```python
def error(w1, w2):
    return w1**2 + w2**2   # bowl shape in 3D

w1, w2 = 3.0, 4.0
lr = 0.1

for step in range(50):
    grad_w1 = 2 * w1
    grad_w2 = 2 * w2
    w1 = w1 - lr * grad_w1
    w2 = w2 - lr * grad_w2

print(f"w1={w1:.4f}, w2={w2:.4f}")   # both approach 0
```
The collection of ALL partial derivatives = the **gradient**. Gradient = direction of steepest *increase* in error. We move **opposite** to it → steepest *decrease* → "gradient descent."

---

## Part 4 — The Chain Rule — How Backpropagation Works

### The Problem

```
Input → Layer 1 → Layer 2 → Layer 3 → Output → Error
```
Easy to calculate how error changes w.r.t. Layer 3's weights (close to the error). Hard for Layer 1's weights (far away, through layers in between).

### The Chain Rule
```
How much does A affect C?
= (How much does A affect B) × (How much does B affect C)

dC/dA = (dC/dB) × (dB/dA)
```

### Concrete Example:
```python
x  = 2.0
w1 = 3.0
w2 = 4.0

# Forward pass
layer1_out = x * w1            # 6
output     = layer1_out * w2   # 24
error      = (output - 10)**2  # 196

# Error change w.r.t. w2 (direct, easy)
d_error_w2 = 2 * (output - 10) * layer1_out
# = 2 * 14 * 6 = 168

# Error change w.r.t. w1 (needs chain rule — w1 is far away)
d_error_w1 = 2 * (output - 10) * w2 * x
# = 2 * 14 * 4 * 2 = 224
```
**This chaining IS backpropagation** — starting from error, working backwards layer by layer, applying the chain rule at each step.

### Backpropagation in PyTorch
```python
import torch

w1 = torch.tensor(3.0, requires_grad=True)
w2 = torch.tensor(4.0, requires_grad=True)
x  = torch.tensor(2.0)

layer1 = x * w1
output = layer1 * w2
error  = (output - 10) ** 2

error.backward()    # PyTorch computes ALL derivatives automatically

print(w1.grad)  # 224. — matches manual calc!
print(w2.grad)  # 168. — matches!

with torch.no_grad():
    w1 -= 0.01 * w1.grad
    w2 -= 0.01 * w2.grad
```
`error.backward()` applies the chain rule through every operation automatically — this is **autograd**.

---

## Part 5 — Where Calculus Fails in Neural Networks

### Failure 1 — Vanishing Gradients
The chain rule multiplies gradients together across layers. If each is small (e.g. 0.1):
```
0.1 × 0.1 × 0.1 × 0.1 = 0.0001
```
With 20 layers: `0.1^20 ≈ 0` — early layers stop learning, completely frozen, **no error, no warning**.

```python
gradient = 1.0
for layer in range(20):
    gradient = gradient * 0.1
    print(f"Layer {20-layer}: gradient = {gradient:.20f}")
# Layer 5: gradient ≈ 0.00000000000000000010  ← basically zero
```
**Fixes:** ReLU activation, skip connections (ResNet), batch normalisation.

### Failure 2 — Exploding Gradients
Opposite problem — large gradients (e.g. 10) multiplied across layers → astronomically large weights → `NaN` loss.
```
# Epoch 1: loss = 2.34
# Epoch 2: loss = 4.21
# Epoch 3: loss = 18.7
# Epoch 4: loss = 847.3
# Epoch 5: loss = nan   ← training dead
```
**Fix — gradient clipping:**
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Failure 3 — Local Minima and Saddle Points
```
Error
  │    \      /\        /
  │     \    /  \      /
  │      \  / ←  \    /
  │       \/  local\  /
  │      local min  \/  ← global minimum (what we want)
  │      minimum
  └──────────────────── Weight
```
Gradient descent might settle in a local minimum (not the deepest valley). In high dimensions, **saddle points** also occur — gradient is zero there but it's not actually a minimum, just a mountain pass; the model gets stuck.

**Fixes:** Momentum (gives "memory" to roll through), Adam optimizer (adapts learning rate per parameter), random restarts.

---

## The Compression Insight

> **Calculus gives every weight a report card: "you caused this much error, here's which direction to move." The chain rule delivers this report card backwards through every layer simultaneously. That's backpropagation. That's how neural networks learn.**

One equation runs all of modern AI:
```
new_weight = old_weight - learning_rate × gradient
```
Adam, momentum, schedulers, batch norm — all improvements on this one line.

---

## How Calculus Connects Forward

```
Calculus + NumPy   → build neural nets from scratch  (Topic 17)
Calculus + PyTorch → autograd handles it for you      (Topic 18)
Gradients          → understanding optimizers          (Topic 19)
Chain rule         → understanding backprop in CNNs    (Topic 20)
Vanishing gradient → understanding why LSTMs exist     (Topic 21)
Gradient flow      → understanding Transformers        (Topic 22)
```

---

## Self-Check Questions (with answers)

**Q: In plain English, what does a gradient tell you about a weight?**
**A:** How much that specific weight is contributing to the error, and which direction to change it to reduce the error.

**Q: Loss goes 2.1 → 4.3 → 18.7 → 847 → NaN. What's happening + fix?**
**A:** Exploding gradients — weights are growing uncontrollably. Fix: gradient clipping (`clip_grad_norm_`).

**Q: First 40 of 50 layers aren't learning at all. Why, mathematically?**
**A:** Vanishing gradients — the chain rule multiplies small per-layer gradients together repeatedly across 40+ layers; the product shrinks towards zero, so updates to early-layer weights become negligible. Fix: ReLU, skip connections, batch norm.

**Q: Why move opposite to the gradient, not the same direction?**
**A:** The gradient points in the direction of steepest *increase* in error. Since the goal is to *minimise* error, you move in the opposite direction — hence "gradient descent."

---

## One-Line Summary

> **The gradient is a report card for every weight: how much error it caused and which way to move. `new_weight = old_weight - learning_rate × gradient` is the one equation that runs all of modern AI.**
