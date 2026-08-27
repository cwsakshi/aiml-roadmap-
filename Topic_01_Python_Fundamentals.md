# __Topic 1 : Python Fundamentals__

**Phase 1 | Month 1 | The Reasoning Layer**
Subtopics: Reading code (not just writing) • Code comprehension & debugging • Best practices & organization

---

## The Core Idea:

Everyone thinks Python is about *writing* code. But as an AI/ML engineer, the most valuable skill is **reading and understanding code written by others.**

Why?
- You'll use libraries written by thousands of developers
- AI tools like ChatGPT will generate code for you — **you need to judge if it's correct**
- Production bugs happen in *other people's* code that you need to fix

---

## 1. Variables and Data Types:

```python
# Basic types
name = "Rahul"        # string
age = 25               # integer
score = 98.5           # float
is_student = True      # boolean

# The ML-important ones:
numbers = [1, 2, 3, 4, 5]               # list — ordered, changeable
person = {"name": "Rahul", "age": 25}   # dictionary — key:value pairs
```

**Why dictionaries matter in ML:** Every ML model's settings (hyperparameters) are stored as dictionaries. Every API response comes as a dictionary. You'll see them everywhere.

---

## 2. Loops — and Why You'll Eventually Stop Using Them:

```python
numbers = [1, 2, 3, 4, 5]
total = 0
for n in numbers:
    total = total + n
print(total)  # 15
```

This works for 5 numbers. But in ML you're often working with **10 million numbers**, not 5.

- A Python loop over 10 million items takes **~45 seconds**
- NumPy does the same operation in **~0.3 seconds**

That's a **150x speed difference**. You learn loops — then learn to stop using them for large data (covered in Topic 2: NumPy).

---

## 3. Functions — Reusable Blocks of Logic:

```python
def calculate_accuracy(correct, total):
    accuracy = correct / total * 100
    return accuracy

result = calculate_accuracy(90, 100)
print(result)  # 90.0
```

Write logic once, use it many times. In ML you'll write functions like `train_model()`, `evaluate_model()`, `preprocess_data()` — these become your building blocks.

---

## 4. Classes — Organising Related Things Together

### Forget the Word "Class" — Think Blueprint

> A **class** is a blueprint. An **object** is the actual thing built from that blueprint.

- Blueprint of a house = **class**
- The actual house you live in = **object**
- 100 different houses built from same blueprint = **100 objects**

### Why We Need Classes

**Without classes — messy:**
```python
student1_name = "Rahul"
student1_age = 22
student1_score = 89

student2_name = "Priya"
student2_age = 21
student2_score = 94

if student1_score > 50:
    print(student1_name + " passed")
if student2_score > 50:
    print(student2_name + " passed")
```

Works for 2 students. Total chaos for 1000.

**With classes — clean:**
```python
class Student:
    def __init__(self, name, age, score):
        self.name = name
        self.age = age
        self.score = score

    def passed(self):
        return self.score > 50

s1 = Student("Rahul", 22, 89)
s2 = Student("Priya", 21, 94)

print(s1.passed())  # True
print(s2.passed())  # True
```

### Dissecting Every Line

```python
class Student:                            # Line 1
    def __init__(self, name, age, score): # Line 2
        self.name = name                  # Line 3
        self.age = age                    # Line 4
        self.score = score                # Line 5

    def passed(self):                     # Line 6
        return self.score > 50            # Line 7
```

- **Line 1:** Declares a new blueprint called `Student`. Capital letter by convention.
- **Line 2:** `__init__` is the **constructor** — runs automatically when you create a new Student. The double underscores mean it's a special Python method.
- **Line 3–5:** `self` means "this specific object I'm creating right now." Like filling a form — each student gets their own name/age/score, they don't overwrite each other.
- **Line 6:** A function inside a class is called a **method**. `self` is always the first argument — refers to the object calling it.
- **Line 7:** When you call `s1.passed()`, Python automatically passes `s1` as `self`. So `self.score` means s1's score specifically.

### Building a Class Step by Step (ML Model Pattern)

**Step 1 — Bare minimum:**
```python
class SimpleModel:
    def __init__(self):
        self.is_trained = False
```

**Step 2 — Add a train method:**
```python
class SimpleModel:
    def __init__(self):
        self.is_trained = False
        self.data = None

    def train(self, data):
        self.data = data
        self.is_trained = True
        print("Model trained on", len(data), "samples")
```

**Step 3 — Add predict with a safety check:**
```python
class SimpleModel:
    def __init__(self):
        self.is_trained = False
        self.data = None

    def train(self, data):
        self.data = data
        self.is_trained = True
        print("Model trained on", len(data), "samples")

    def predict(self, new_value):
        if not self.is_trained:
            print("Train the model first!")
            return None
        average = sum(self.data) / len(self.data)
        return "above average" if new_value > average else "below average"
```

```python
model = SimpleModel()
model.predict(10)          # "Train the model first!"
model.train([2,4,6,8,10])
print(model.predict(9))    # "above average"
print(model.predict(3))    # "below average"
```

This exact pattern (`fit`/`train` then `predict`) is used by **every** ML library: Scikit-learn, PyTorch, etc.

### Inheritance — One Class Borrowing From Another

```python
class BaseModel:
    def __init__(self, name):
        self.name = name
        self.is_trained = False

    def save(self):
        print(f"Saving {self.name} model...")

    def log(self, message):
        print(f"[{self.name}] {message}")


class SpamDetector(BaseModel):       # inherits from BaseModel
    def predict(self, email):
        self.log("Checking email...")
        return "spam" if "lottery" in email else "not spam"


class SentimentAnalyser(BaseModel):  # also inherits from BaseModel
    def predict(self, text):
        self.log("Analysing sentiment...")
        return "positive" if ("good" in text or "love" in text) else "negative"
```

Both child classes get `save()` and `log()` for free — that's **inheritance**. PyTorch's `nn.Module` is a parent class — every neural network you build inherits from it.

---

## 5. The Silent Failures — Where Python Kills You in Production

### Failure 1 — Type Confusion

```python
age = input("Enter age: ")    # user types 25 → but it's a STRING
print(age + age)               # "2525" not 50!
```
`"25" + "25"` concatenates strings instead of adding numbers. No crash — just a wrong result.

```python
data = ["1.5", "2.3", "4.1"]
numbers = [int(x) for x in data]   # ERROR — can't convert "1.5" to int
```

**Fix:** Always verify types: `type(age)`, `data.dtype` (for NumPy).

### Failure 2 — Mutable Default Arguments

```python
def add_item(item, my_list=[]):
    my_list.append(item)
    return my_list

print(add_item("apple"))    # ['apple']
print(add_item("banana"))   # ['apple', 'banana'] ← WRONG! list persists across calls
print(add_item("mango"))    # ['apple', 'banana', 'mango'] ← WORSE
```

**Why:** The default `[]` is created **once**, when the function is *defined* — not every call. That same list object is reused and keeps growing.

**Fix:**
```python
def add_item(item, my_list=None):
    if my_list is None:
        my_list = []          # fresh list every call
    my_list.append(item)
    return my_list
```

**ML danger:** A function collecting training data with a mutable default silently accumulates data across runs — contaminating your dataset. Test metrics can look great because test data leaked into training.

### Failure 3 — Circular References and Memory Leaks

```python
class ModelCache:
    def __init__(self):
        self.model = None
        self.cache = self    # object refers to itself!
```

Python can't easily garbage-collect this. In ML, loading large models (several GB) repeatedly without cleanup:

```python
results = []
for i in range(100):
    model = load_big_model()     # loads 2GB model each time
    result = model.predict(data)
    results.append(result)
    # model is never deleted — 200GB of memory eventually used!
```

**Fix:**
```python
import gc

for i in range(100):
    model = load_big_model()
    result = model.predict(data)
    results.append(result)
    del model
    gc.collect()
```

### Failure 4 — Variable Scope Confusion

```python
total = 0

def add_numbers(a, b):
    total = a + b     # creates a NEW local variable, separate from outer one
    return total

add_numbers(5, 3)
print(total)   # still 0!
```

A function **cannot reassign** an outer variable — it creates a local copy. But it **CAN modify** the contents of a mutable object (list/dict) passed into it:

```python
data = [1, 2, 3, 4, 5]

def clean_data(dataset):
    dataset.append(999)   # MODIFIES the original list!
    return dataset

clean_data(data)
print(data)  # [1, 2, 3, 4, 5, 999] ← original changed!
```

**Fix:**
```python
def clean_data(dataset):
    dataset = dataset.copy()    # work on a copy
    dataset.append(999)
    return dataset
```

### Failure 5 — Floating Point Errors

```python
print(0.1 + 0.2)   # 0.30000000000000004, not 0.3
```

This is how **all computers** represent decimals in binary — some decimals can't be stored perfectly.

```python
score = 0.1 + 0.2
if score == 0.3:           # False! 0.300...004 ≠ 0.3
    print("Perfect score")
else:
    print("Not perfect")   # this prints, even though mathematically it should be 0.3
```

**Fix:**
```python
import math
if math.isclose(score, 0.3):
    print("Perfect score")
```

**ML danger:** Checking thresholds like "is accuracy above 0.9?" with `==` can silently misfire due to floating point imprecision.

---

## The Big Insight

> **Python trusts you completely. It will do exactly what you told it — even if what you told it is wrong. It won't warn you unless it literally cannot proceed.**

As an ML engineer this means:
- Your model can train perfectly on corrupted data
- Your accuracy can look great due to a data leak
- Your server can slowly run out of memory
- Your predictions can be off by tiny floating point errors

And you'll have no idea unless you specifically check.

---

## Self-Check Questions (with answers)

**Q: What's wrong with this code?**
```python
def collect_predictions(prediction, results=[]):
    results.append(prediction)
    return results
```
**A:** Mutable default argument — `results` is not reset to a fresh list each call; it persists and accumulates across calls.

**Q: What does this print, and why?**
```python
numbers = [10, 20, 30]
def double_first(lst):
    lst[0] = lst[0] * 2
double_first(numbers)
print(numbers)
```
**A:** `[20, 20, 30]` — lists are mutable, so the function modifies the original list directly through its reference.

**Q: You're loading a large ML model 50 times in a loop to make predictions. What silent failure are you risking?**
**A:** Memory leak / OOM crash — models are huge (GB-scale); without deleting/cleaning up between loads, memory fills up silently and the server crashes.

---

## One-Line Summary

> **Python is a language for reading and organising logic — not for raw speed. When speed matters, you hand off to C-backed libraries (NumPy, PyTorch) underneath. And Python trusts you blindly — your job is knowing where it silently betrays you.**
