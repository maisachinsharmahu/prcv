import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.cvtColor(cv2.imread("sample.jpg"), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]

src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
dst = np.float32([[60, 40], [w - 40, 0], [w - 110, h - 20], [20, h - 80]])
H = cv2.getPerspectiveTransform(src, dst)
print("homography H:\n", H.round(4))

p = H @ [w - 1, h - 1, 1]
print("corner (w-1, h-1) maps to:", (p[:2] / p[2]).round(2))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(img); ax[0].set_title("Original")
ax[1].imshow(cv2.warpPerspective(img, H, (w, h))); ax[1].set_title("Perspective transformed")
for a in ax:
    a.axis("off")
plt.show()
