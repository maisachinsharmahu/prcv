import numpy as np
import matplotlib.pyplot as plt

def gaussian_pdf(x, mu, var):
    return np.exp(-(x - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)

x = np.linspace(-6, 6, 600)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for mu in (-2, 0, 2):
    ax[0].plot(x, gaussian_pdf(x, mu, 1), label=f"mean = {mu}")
for var in (0.3, 1, 3):
    ax[1].plot(x, gaussian_pdf(x, 0, var), label=f"variance = {var}")
for a, title in zip(ax, ("Effect of the mean", "Effect of the variance")):
    a.set_title(title); a.legend()
plt.show()

print("peak of N(0, 1):", round(gaussian_pdf(0, 0, 1), 4))
print("area under N(0, 1):", round(np.sum(gaussian_pdf(x, 0, 1)) * (x[1] - x[0]), 4))
