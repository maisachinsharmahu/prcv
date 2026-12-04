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
