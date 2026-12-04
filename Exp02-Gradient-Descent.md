# Experiment 2: Gradient Descent

> **File:** `exp2.py`  |  **Tools:** Python 3.13, NumPy and Matplotlib, MacOS

## 🎯 Aim

Implement the gradient descent algorithm to find the minimum of a function.

## 📘 Theory

Gradient descent is an iterative optimisation method used to minimise a cost function. Starting from an initial guess, the parameter is moved a small step in the direction opposite to the gradient, because the negative gradient points towards the steepest decrease of the function. The update rule for a single parameter w is:

- **Cost function J(w)**: the quantity to be minimised. Here J(w) = (w − 5)² + 2, whose minimum is at w = 5.
- **Gradient**: the slope dJ/dw of the cost at the current point. Near the minimum it becomes almost zero.
- **Learning rate (α)**: the step size. If it is too small convergence is slow, and if it is too large the steps overshoot the minimum.

### 📐 Formulas

$$ {w}_{\text{new}} = {w}_{\text{old}} - \alpha \frac{\partial J\left(w\right)}{\partial w} $$

## 🪜 Algorithm / Steps

1. Define the cost function J(w) and its derivative.
2. Start from w = -4 and choose the learning rate α = 0.2.
3. Repeat the update w = w − α · dJ/dw for 15 iterations and store every value.
4. Print w and J(w) every five iterations.
5. Plot the path on the cost curve.

## 💻 Code

```python
import numpy as np
import matplotlib.pyplot as plt

J = lambda w: (w - 5) ** 2 + 2
dJ = lambda w: 2 * (w - 5)

w, lr = -4.0, 0.2
path = [w]
for _ in range(15):
    w -= lr * dJ(w)
    path.append(w)

print("iter       w      J(w)")
for i in range(0, 16, 5):
    print(f"{i:>4} {path[i]:7.4f} {J(path[i]):9.4f}")
print(f"minimum found at w = {path[-1]:.4f}, J(w) = {J(path[-1]):.4f}")

axis = np.linspace(-6, 12, 200)
plt.plot(axis, J(axis), color="gray")
plt.plot(path, [J(p) for p in path], "o-", color="crimson")
plt.xlabel("w"); plt.ylabel("J(w)"); plt.title("Gradient descent path")
plt.show()
```

## 🖥️ Output

```text
iter       w      J(w)
   0 -4.0000   83.0000
   5  4.3002    2.4898
  10  4.9456    2.0030
  15  4.9958    2.0000
minimum found at w = 4.9958, J(w) = 2.0000
```

<p align="center"><img src="images/exp2_fig1.png" width="720" alt="Figure" /></p>

## ✅ Result

Starting from w = −4, the value reached 4.9958 after 15 iterations, which is very close to the true minimum w = 5 where J = 2. The cost fell from 83 to 2.0000.

## 🎤 Viva Questions

**Q. What is gradient descent?**  
A. An iterative method that moves the parameters in the direction opposite to the gradient to reach a minimum of a function.

**Q. What is the learning rate?**  
A. The size of each step; it is the factor that multiplies the gradient.

**Q. What happens if the learning rate is too large?**  
A. The steps overshoot the minimum and the cost may oscillate or even diverge.

**Q. When does the algorithm stop?**  
A. When the length of the gradient is smaller than a tolerance or a maximum number of steps is reached.

**Q. Why does a convex function help?**  
A. It has a single global minimum, so gradient descent cannot get stuck in a local one.

---
[⬅ Back to index](README.md)
