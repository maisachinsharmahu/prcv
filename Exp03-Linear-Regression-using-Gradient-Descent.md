# Experiment 3: Linear Regression using Gradient Descent

> **File:** `exp3.py`  |  **Tools:** Python 3.13, NumPy and Matplotlib, MacOS

## 🎯 Aim

Implement linear regression using gradient descent.

## 📘 Theory

Linear regression is a supervised learning technique that models a continuous output as a straight-line function of the input. For one input feature the hypothesis, the cost function (mean squared error) and the gradient descent update for each parameter are:

- **Bias column**: a column of ones is added to the input so that the intercept θ₀ is learned like any other weight.
- **Mean squared error**: measures the average squared distance between the predictions and the actual values.
- **R² score**: tells how much of the variation in y is explained by the model (1.0 is a perfect fit).
- **Normal equation**: the closed-form solution, used here to verify the answer of gradient descent.

### 📐 Formulas

$$ {h}_{\theta }\left(x\right) = {\theta }_{0} + {\theta }_{1}x $$

$$ J\left(\theta \right) = \frac{1}{2m}\sum_{i = 1}^{m} {\left({h}_{\theta }\left({x}^{\left(i\right)}\right) - {y}^{\left(i\right)}\right)}^{2} $$

$$ {\theta }_{j} := {\theta }_{j} - \frac{\alpha }{m}\sum_{i = 1}^{m} \left({h}_{\theta }\left({x}^{\left(i\right)}\right) - {y}^{\left(i\right)}\right){x}_{j}^{\left(i\right)} $$

## 🪜 Algorithm / Steps

1. Generate 80 noisy data points from the line y = 4 + 3x.
2. Add a column of ones to X and initialise θ with zeros.
3. Run gradient descent for 3000 epochs (α = 0.02).
4. Compare θ with the normal-equation solution and calculate the R² score.
5. Plot the fitted line over the data.

## 💻 Code

```python
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)
n = 80
x = rng.uniform(0, 10, n)
y = 4 + 3 * x + rng.normal(0, 2.0, n)

X = np.column_stack([np.ones(n), x])
theta = np.zeros(2)
for _ in range(3000):
    theta -= 0.02 * X.T @ (X @ theta - y) / n

theta_ne = np.linalg.inv(X.T @ X) @ X.T @ y
r2 = 1 - np.sum((y - X @ theta) ** 2) / np.sum((y - y.mean()) ** 2)
print("gradient descent :", theta.round(4))
print("normal equation  :", theta_ne.round(4))
print("R-squared        :", round(r2, 4))

plt.scatter(x, y, s=15)
plt.plot([0, 10], theta[0] + theta[1] * np.array([0, 10]), "r")
plt.xlabel("x"); plt.ylabel("y"); plt.title("Fitted line")
plt.show()
```

## 🖥️ Output

```text
gradient descent : [4.6394 2.8178]
normal equation  : [4.6394 2.8178]
R-squared        : 0.958
```

<p align="center"><img src="images/exp3_fig1.png" width="720" alt="Figure" /></p>

## ✅ Result

Gradient descent gave θ₀ = 4.6394 and θ₁ = 2.8178, exactly equal to the normal-equation solution, with an R² score of 0.958. The fitted line follows the data points closely.

## 🎤 Viva Questions

**Q. What is the cost function of linear regression?**  
A. Half of the mean squared error between the predictions and the true values.

**Q. Why are the features standardised?**  
A. So that all features have a similar scale and gradient descent converges quickly with one learning rate.

**Q. What is the normal equation?**  
A. A closed form solution of least squares, w = (XᵀX)⁻¹Xᵀy, used here to check gradient descent.

**Q. What does R² show?**  
A. The share of the variation of the target that the model explains.

**Q. What is the role of the bias term?**  
A. It lets the fitted line or plane have a value other than zero when all inputs are zero.

---
[⬅ Back to index](README.md)
