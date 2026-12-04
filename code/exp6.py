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
