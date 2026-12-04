import cv2
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)
P = np.column_stack([rng.uniform(-1, 1, 40), rng.uniform(-1, 1, 40), rng.uniform(4, 8, 40)])
K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], np.float64)
R2, _ = cv2.Rodrigues(np.array([0.0, 0.12, 0.03]))

p1 = cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, None)[0].reshape(-1, 2) + rng.normal(0, 0.3, (40, 2))
p2 = cv2.projectPoints(P, R2, np.array([[-1.0], [0.05], [0.1]]), K, None)[0].reshape(-1, 2) + rng.normal(0, 0.3, (40, 2))

F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.99)
F /= F[2, 2]
print("fundamental matrix F:\n", F.round(6))
print("rank of F:", np.linalg.matrix_rank(F, tol=1e-6), "| inliers:", int(mask.sum()), "/ 40")

h1, h2 = np.column_stack([p1, np.ones(40)]), np.column_stack([p2, np.ones(40)])
print("mean |x2' F x1|:", round(np.abs(np.sum(h2 * (h1 @ F.T), axis=1)).mean(), 4))

lines = cv2.computeCorrespondEpilines(p1[:6].reshape(-1, 1, 2), 1, F).reshape(-1, 3)
xs = np.array([0, 640])
plt.scatter(p2[:, 0], p2[:, 1], s=12, c="gray")
for (a, b, c), q, col in zip(lines, p2[:6], plt.cm.tab10(range(6))):
    plt.plot(xs, -(a * xs + c) / b, color=col)
    plt.scatter(*q, color=col, edgecolor="k")
plt.xlim(0, 640); plt.ylim(480, 0); plt.title("Epipolar lines in image 2")
plt.show()
