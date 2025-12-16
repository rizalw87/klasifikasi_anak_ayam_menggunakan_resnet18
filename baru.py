import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def show(img, title, gray=False):
    plt.figure(figsize=(5, 5))
    if gray:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()


def run(image_path, resize_dim=(224, 224)):

    img = cv2.imread(image_path)
    if img is None:
        print("❌ Gambar tidak ditemukan!")
        return

    # =====================
    # 1. ORIGINAL
    # =====================
    original = img
    show(original, "Original")

    # =====================
    # 2. RESIZE
    # =====================
    resized = cv2.resize(original, resize_dim)
    show(resized, "Resize")

    # =====================
    # 3. MASKING HSV
    # =====================
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    lower = np.array([10, 40, 20])
    upper = np.array([50, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel)

    show(mask, "Masking", gray=True)

    # =====================
    # 4. CROP
    # =====================
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("⚠ Tidak ada objek ditemukan.")
        return

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    pad = 5
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(resized.shape[1], x + w + pad), min(resized.shape[0], y + h + pad)

    cropped = resized[y1:y2, x1:x2]

    show(cropped, "Crop")

    # =====================
    # 5. ENHANCEMENT (CLAHE)
    # =====================
    lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l2 = clahe.apply(l)

    merged = cv2.merge((l2, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    show(enhanced, "Enhancement (CLAHE)")

    # =====================
    # 6. SHARPENING
    # =====================
    kernel_sharp = np.array([[0, -0.5, 0],
                             [-0.5, 3, -0.5],
                             [0, -0.5, 0]])

    final = cv2.filter2D(enhanced, -1, kernel_sharp)

    # masking crop lagi
    mask_crop = mask[y1:y2, x1:x2]
    final[mask_crop == 0] = 0

    show(final, "Final Output")

    # =====================
    # 7. HISTOGRAM HSV
    # =====================
    hsv_final = cv2.cvtColor(final, cv2.COLOR_BGR2HSV)
    channels = ("Hue", "Sat", "Val")
    ranges = [(0, 180), (0, 256), (0, 256)]

    plt.figure(figsize=(6, 4))
    for i, name in enumerate(channels):
        hist = cv2.calcHist([hsv_final], [i], None, [64], ranges[i])
        hist = cv2.GaussianBlur(hist, (9, 9), 0)
        hist /= hist.max()
        plt.plot(hist, label=name)

    plt.legend()
    plt.title("Histogram HSV - Final")
    plt.show()

    # =====================
    # 8. HSV 3D SCATTER
    # =====================
    hsv_flat = hsv_final.reshape(-1, 3)
    bgr_flat = final.reshape(-1, 3)

    sample = np.random.choice(hsv_flat.shape[0], 2000)
    pts = hsv_flat[sample]
    colors = bgr_flat[sample][:, ::-1] / 255.0

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, s=5)

    ax.set_xlabel("Hue")
    ax.set_ylabel("Saturation")
    ax.set_zlabel("Value")
    ax.set_title("HSV 3D Scatter")
    plt.show()


# ==========================
#   RUN
# ==========================
if _name_ == "_main_":
    run("contohayam.jpg")