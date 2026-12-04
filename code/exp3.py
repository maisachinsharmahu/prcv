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
