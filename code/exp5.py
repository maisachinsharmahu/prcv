import cv2
import matplotlib.pyplot as plt

bgr = cv2.imread("sample.jpg")
img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]
print("shape:", img.shape, "| pixel [100, 100]:", img[100, 100])

gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
resized = cv2.resize(img, (200, 200))
rotated = cv2.warpAffine(img, cv2.getRotationMatrix2D((w // 2, h // 2), 45, 1.0), (w, h))
flipped = cv2.flip(img, 1)
cropped = img[50:250, 100:350]
blurred = cv2.GaussianBlur(img, (15, 15), 0)
print("gray:", gray.shape, "| resized:", resized.shape, "| cropped:", cropped.shape)

items = [(img, "Original"), (gray, "Grayscale"), (resized, "Resized"), (rotated, "Rotated 45"),
         (flipped, "Flipped"), (cropped, "Cropped"), (blurred, "Blurred")]
fig, axes = plt.subplots(2, 4, figsize=(13, 6))
for ax in axes.ravel():
    ax.axis("off")
for ax, (im, title) in zip(axes.ravel(), items):
    ax.imshow(im, cmap="gray" if im.ndim == 2 else None); ax.set_title(title)
plt.show()
