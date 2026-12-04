# Experiment 9: Fundamental Matrix

> **File:** `exp9.py`  |  **Tools:** Python 3.13, OpenCV (cv2), NumPy and Matplotlib, MacOS

## 🎯 Aim

Compute the fundamental matrix from point correspondences of two images.

## 📘 Theory

When the same 3-D scene is seen from two camera positions, the fundamental matrix F captures the epipolar geometry between the two images. For a point x in the first image, its matching point x' in the second image must lie on the line F·x, called the epipolar line. This gives the epipolar constraint:

- **Fundamental matrix (F)**: a 3 × 3 matrix of rank 2 that links matching points of two views.
- **Epipolar line**: the line in the second image on which the match of a first-image point must lie.
- **RANSAC**: ignores wrong matches (outliers) while estimating F.
- **Eight-point algorithm**: F can be estimated from at least eight point pairs.

### 📐 Formulas

$$ {x'}^{T} F x = 0, \text{rank}\left(F\right) = 2 $$

## 🪜 Algorithm / Steps

1. Create 40 random 3-D points in front of two cameras (the second one shifted and slightly rotated).
2. Project the points into both images and add a little pixel noise.
3. Estimate F using cv2.findFundamentalMat() with RANSAC.
4. Check the rank of F and the epipolar residual |x'ᵀ F x|.
5. Draw the epipolar lines in the second image for six chosen points.

## 💻 Code

```python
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
```

## 🖥️ Output

```text
fundamental matrix F:
 [[ 1.00000e-06  1.70000e-05 -1.04810e-02]
 [-2.00000e-06 -3.00000e-06 -1.10566e-01]
 [ 9.10000e-03  1.06601e-01  1.00000e+00]]
rank of F: 2 | inliers: 37 / 40
mean |x2' F x1|: 0.0343
```

<p align="center"><img src="images/exp9_fig1.png" width="720" alt="Figure" /></p>

## ✅ Result

The estimated F has rank 2 and 37 of the 40 points were accepted as inliers. The average value of |x'ᵀ F x| was only 0.0343, which confirms the epipolar constraint. In the plot, each epipolar line passes through its matching point.

## 🎤 Viva Questions

**Q. What is the fundamental matrix?**  
A. A 3 × 3 matrix that links the matching points of two views of the same scene: x′ᵀFx = 0.

**Q. What is an epipolar line?**  
A. The line in the second image on which the match of a point of the first image must lie.

**Q. What is the rank of F and why?**  
A. Rank 2, so that all epipolar lines meet in one point, the epipole.

**Q. Why are the points normalised in the eight-point algorithm?**  
A. It makes the solution numerically stable.

**Q. How many matches are needed at least?**  
A. Eight for the linear method, because F has eight degrees of freedom up to scale.

---
[⬅ Back to index](README.md)
