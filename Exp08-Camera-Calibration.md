# Experiment 8: Camera Calibration

> **File:** `exp8.py`  |  **Tools:** Python 3.13, OpenCV (cv2), NumPy and Matplotlib, MacOS

## 🎯 Aim

Implement camera calibration using a chessboard pattern.

## 📘 Theory

Camera calibration estimates the intrinsic parameters of a camera (focal lengths and principal point, collected in the matrix K) and its lens distortion coefficients. It also gives the rotation R and translation t of the camera for each picture. These are needed to correct lens distortion and to measure real-world sizes from images. The pinhole camera model relates a 3-D point to its pixel position as:

- **Intrinsic matrix (K)**: focal lengths fx, fy and the principal point (cx, cy).
- **Distortion coefficients**: describe the bending of straight lines caused by the lens.
- **Extrinsic parameters (R, t)**: position and orientation of the camera for every image.
- **Reprojection error**: pixel distance between the detected corners and the corners re-projected with the estimated parameters.

### 📐 Formulas

$$ s \tilde{m} = K \left[R | t\right] \tilde{M} $$

$$ K = \left({f}_{x}, {f}_{y}, {c}_{x}, {c}_{y}\right) $$

## 🪜 Algorithm / Steps

1. Create a 9 × 6 chessboard image and render it from 12 different viewpoints using a camera of known matrix.
2. Detect the inner corners in every image with cv2.findChessboardCorners() and refine them with cornerSubPix().
3. Pair the 2-D corners with the known 3-D board points.
4. Call cv2.calibrateCamera() and print the RMS error, K and the distortion coefficients.
5. Display the detected corners of one image.

## 💻 Code

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

cols, rows, sq = 9, 6, 40
board = np.full(((rows + 1) * sq, (cols + 1) * sq), 255, np.uint8)       # chessboard picture
for r in range(rows + 1):
    for c in range(cols + 1):
        if (r + c) % 2 == 0:
            board[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq] = 0
board = cv2.copyMakeBorder(board, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)

K_true = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1]], np.float64)
rng = np.random.default_rng(3)
objp = np.zeros((rows * cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

obj_pts, img_pts, views = [], [], []
for _ in range(12):                                       # render the board from 12 viewpoints
    Rm, _ = cv2.Rodrigues(rng.uniform(-0.45, 0.45, 3))
    t = np.array([-180, -120, 900]) + rng.uniform([-40, -30, -100], [40, 30, 150])
    shift = np.array([[1, 0, -100], [0, 1, -100], [0, 0, 1]], np.float64)
    view = cv2.warpPerspective(board, K_true @ np.column_stack([Rm[:, 0], Rm[:, 1], t]) @ shift, (640, 480), borderValue=200)
    ok, corners = cv2.findChessboardCorners(view, (cols, rows))
    if ok:
        img_pts.append(cv2.cornerSubPix(view, corners, (11, 11), (-1, -1), crit))
        obj_pts.append(objp); views.append(view)
print(f"chessboard found in {len(views)} / 12 images")

rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (640, 480), None, None)
print("RMS reprojection error:", round(rms, 4), "pixels")
print("estimated K:\n", K.round(2))
print("true K:\n", K_true)
print("distortion coefficients:", dist.ravel().round(4))

vis = cv2.cvtColor(views[0], cv2.COLOR_GRAY2RGB)
cv2.drawChessboardCorners(vis, (cols, rows), img_pts[0], True)
plt.imshow(vis); plt.title("Detected corners"); plt.axis("off")
plt.show()
```

## 🖥️ Output

```text
chessboard found in 12 / 12 images
RMS reprojection error: 0.0977 pixels
estimated K:
 [[699.82   0.   320.69]
 [  0.   699.9  240.7 ]
 [  0.     0.     1.  ]]
true K:
 [[700.   0. 320.]
 [  0. 700. 240.]
 [  0.   0.   1.]]
distortion coefficients: [ 5.700e-03 -7.230e-02  3.000e-04  7.000e-04  3.776e-01]
```

<p align="center"><img src="images/exp8_fig1.png" width="720" alt="Figure" /></p>

## ✅ Result

The chessboard was found in all 12 images. The RMS reprojection error was only 0.0977 pixels, and the estimated focal lengths (699.82 and 699.9) and principal point (320.69, 240.7) match the true values 700 and (320, 240).

## 🎤 Viva Questions

**Q. What does camera calibration find?**  
A. The intrinsic parameters (focal lengths, principal point and distortion) of a camera.

**Q. What is in the intrinsic matrix K?**  
A. The focal lengths fx and fy and the image centre cx and cy in pixels.

**Q. Why is a chessboard used?**  
A. Its corners are easy to detect with sub-pixel accuracy and the real spacing is known.

**Q. What is the reprojection error?**  
A. The distance in pixels between the detected corners and the corners projected with the estimated parameters.

**Q. What are extrinsic parameters?**  
A. The rotation and translation of the camera relative to the board for each picture.

---
[⬅ Back to index](README.md)
