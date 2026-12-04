# Experiment 6: Geometric Transformation

> **File:** `exp6.py`  |  **Tools:** Python 3.13, OpenCV (cv2), NumPy and Matplotlib, MacOS

## 🎯 Aim

Implement geometric transformations (scaling, translation, rotation, shear and affine) on an image.

## 📘 Theory

A geometric transformation changes the position of pixels without changing their colour. All the transformations below are affine, which means straight lines remain straight and parallel lines remain parallel. Every affine transform can be written with a 2 × 3 matrix, applied as:

- **Scaling**: changes the size of the image.
- **Translation**: shifts the image along the x and y axes.
- **Rotation**: turns the image about a centre point by a given angle.
- **Shear**: slants the image along one axis.
- **General affine**: obtained from three pairs of corresponding points using cv2.getAffineTransform().

### 📐 Formulas

$$ x' = {a}_{11}x + {a}_{12}y + {t}_{x} $$

$$ y' = {a}_{21}x + {a}_{22}y + {t}_{y} $$

## 🪜 Algorithm / Steps

1. Read the image and convert it to RGB.
2. Scale it to 0.6× with cv2.resize().
3. Build the translation, rotation and shear matrices and apply them with cv2.warpAffine().
4. Print the matrices and show every result in one figure.

## 💻 Code

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.cvtColor(cv2.imread("sample.jpg"), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]

T = np.float32([[1, 0, 80], [0, 1, 40]])
R = cv2.getRotationMatrix2D((w / 2, h / 2), -30, 1.0)
S = np.float32([[1, 0.3, 0], [0, 1, 0]])
print("translation matrix:\n", T)
print("rotation matrix (-30 deg):\n", R.round(3))
print("shear matrix:\n", S)

items = [(img, "Original"),
         (cv2.resize(img, None, fx=0.6, fy=0.6), "Scaled 0.6x"),
         (cv2.warpAffine(img, T, (w, h)), "Translated"),
         (cv2.warpAffine(img, R, (w, h)), "Rotated"),
         (cv2.warpAffine(img, S, (int(w + 0.3 * h), h)), "Sheared")]
fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
for ax, (im, title) in zip(axes, items):
    ax.imshow(im); ax.set_title(title); ax.axis("off")
plt.show()
```

## 🖥️ Output

```text
translation matrix:
 [[ 1.  0. 80.]
 [ 0.  1. 40.]]
rotation matrix (-30 deg):
 [[  0.866  -0.5   105.211]
 [  0.5     0.866 -92.654]]
shear matrix:
 [[1.  0.3 0. ]
 [0.  1.  0. ]]
```

<p align="center"><img src="images/exp6_fig1.png" width="720" alt="Figure" /></p>

## ✅ Result

The image was scaled to 0.6×, translated by (80, 40) pixels, rotated by −30° and sheared by a factor of 0.3. All outputs are shown in the figure.

## 🎤 Viva Questions

**Q. What are homogeneous coordinates?**  
A. The point (x, y) is written as (x, y, 1), so that translation also becomes a matrix multiplication.

**Q. What is an affine transformation?**  
A. A combination of scaling, rotation, shear and translation; parallel lines stay parallel.

**Q. How is a rotation about the centre of the image done?**  
A. Move the centre to the origin, rotate, and move back; the three matrices are multiplied.

**Q. What does the determinant of the matrix tell?**  
A. The factor by which the area of the image changes.

**Q. Does the order of the matrices matter?**  
A. Yes, matrix multiplication is not commutative, so a different order gives a different result.

---
[⬅ Back to index](README.md)
