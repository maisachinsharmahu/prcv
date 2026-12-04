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
