import cv2
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# === ENHANCEMENT: CLAHE + SHARPENING ===
def enhance_image(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    enhanced = cv2.merge((l2, a, b))
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    kernel = np.array([[0, -0.5, 0],
                       [-0.5, 3, -0.5],
                       [0, -0.5, 0]])
    sharpened = cv2.filter2D(enhanced_bgr, -1, kernel)
    return sharpened

# === HISTOGRAM HSV ===
def plot_histogram(image, filename, output_folder):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    channels = ('Hue', 'Saturation', 'Value')
    ranges = [(0, 180), (0, 256), (0, 256)]  # rentang channel HSV
    plt.figure(figsize=(5, 3))

    for i, channel in enumerate(channels):
        # Histogram lebih halus: bin 64
        hist = cv2.calcHist([hsv], [i], None, [64], ranges[i])
        hist = cv2.GaussianBlur(hist, (9, 9), 0)
        hist = hist / hist.max()
        color = 'r' if i == 0 else ('g' if i == 1 else 'b')
        plt.plot(hist, color=color, label=channel)

    plt.title(f'Histogram HSV - {filename}')
    plt.xlabel('Intensitas (bin)')
    plt.ylabel('Frekuensi Normalized')
    plt.legend()
    plt.tight_layout()

    hist_path = os.path.join(output_folder, f"{filename}_hist.png")
    plt.savefig(hist_path)
    plt.close()

def plot_hsv_3d(image, filename, output_folder, sample=5000):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    total_pixels = h * w
    sample = min(sample, total_pixels)

    # ambil pixel acak
    idx = np.random.choice(total_pixels, sample, replace=False)
    
    hsv_flat = hsv.reshape(-1, 3)
    bgr_flat = image.reshape(-1, 3)

    sampled_hsv = hsv_flat[idx]
    sampled_bgr = bgr_flat[idx]

    H = sampled_hsv[:, 0]
    S = sampled_hsv[:, 1]
    V = sampled_hsv[:, 2]

    # warna sesuai pixel asli (BGR → RGB → 0..1)
    colors = sampled_bgr[:, ::-1] / 255.0

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(H, S, V, s=10, c=colors)

    ax.set_xlabel("Hue")
    ax.set_ylabel("Saturation")
    ax.set_zlabel("Value")
    ax.set_title(f"HSV 3D - {filename}")

    save_path = os.path.join(output_folder, f"{filename}_hsv3d.png")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# === EKSTRAKSI FITUR WARNA HSV ===
def extract_color_features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None,
                        [8, 8, 8],
                        [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

# === MENGGABUNGKAN VISUALISASI TAHAP ===
def combine_stages(stages, labels, filename, save_path):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    color = (255, 255, 255)
    thickness = 1

    h = min(i.shape[0] for i in stages)
    resized_imgs = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in stages]

    labeled_imgs = []
    for img, label in zip(resized_imgs, labels):
        h_img, w_img = img.shape[:2]
        label_area = np.zeros((40, w_img, 3), dtype=np.uint8)
        text_size = cv2.getTextSize(label, font, scale, thickness)[0]
        text_x = (w_img - text_size[0]) // 2
        text_y = (40 + text_size[1]) // 2
        cv2.putText(label_area, label, (text_x, text_y), font, scale,
                    color, thickness, cv2.LINE_AA)
        labeled = np.vstack((img, label_area))
        labeled_imgs.append(labeled)

    combined = cv2.hconcat(labeled_imgs)
    cv2.imwrite(save_path, combined)

# ======= Utilities for statistics =======
def channel_stats(img):
    means = cv2.mean(img)[:3]
    stds = [float(np.std(img[:, :, i].astype(np.float32))) for i in range(3)]
    return (float(means[2]), float(means[1]), float(means[0])), tuple(stds[::-1])

def hsv_channel_stats(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    means = [float(hsv[:, :, i].mean()) for i in range(3)]
    stds = [float(hsv[:, :, i].std()) for i in range(3)]
    return tuple(means), tuple(stds)

def histogram_entropy_skewness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total = hist.sum()
    if total == 0:
        return 0.0, 0.0
    p = hist / total
    p_nonzero = p[p > 0]
    entropy = -np.sum(p_nonzero * np.log2(p_nonzero))

    values = np.arange(256)
    mean = np.sum(values * p)
    var = np.sum(((values - mean) ** 2) * p)
    std = np.sqrt(var) if var > 0 else 1.0
    skewness = np.sum(((values - mean) ** 3) * p) / (std**3) if std > 0 else 0.0
    return float(entropy), float(skewness)


# =====================================
#  SEGMENT + RESIZE + MASKING + CROP + ENHANCE
# =====================================
def segment_crop_enhance_resize(input_folder, output_folder,
                                fitur_data, metrics_list, label, resize_dim=(224, 224)):

    os.makedirs(output_folder, exist_ok=True)

    folder_final = os.path.join(output_folder, "final")
    folder_gabungan = os.path.join(output_folder, "gabungan")
    folder_hist = os.path.join(output_folder, "histogram")
    folder_enhancement = os.path.join(output_folder, "enhancement")
    folder_hsv3d = os.path.join(output_folder, "HSV3D")

    os.makedirs(folder_final, exist_ok=True)
    os.makedirs(folder_gabungan, exist_ok=True)
    os.makedirs(folder_hist, exist_ok=True)
    os.makedirs(folder_enhancement, exist_ok=True)
    os.makedirs(folder_hsv3d, exist_ok=True)

    files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not files:
        print(f"❌ Tidak ada gambar di {input_folder}")
        return

    lower_color = np.array([10, 40, 20], dtype=np.uint8)
    upper_color = np.array([50, 255, 255], dtype=np.uint8)

    counter = 1
    for filename in sorted(files):

        path = os.path.join(input_folder, filename)
        image = cv2.imread(path)
        if image is None:
            print(f"[SKIP] Gagal baca {filename}")
            continue

        stage_images = [image]
        stage_labels = ['Original']

        # ===== 1. RESIZE DULU =====
        resized = cv2.resize(image, resize_dim, interpolation=cv2.INTER_AREA)
        stage_images.append(resized)
        stage_labels.append('Resize')

        # ===== 2. MASKING PADA HASIL RESIZE =====
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_color, upper_color)

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=1)

        stage_images.append(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
        stage_labels.append('Masking')

        # ===== 3. CROP SETELAH RESIZE =====
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"[⚠] Tidak ada objek pada {filename}")
            continue

        largest = max(contours, key=cv2.contourArea)

        x, y, w, h = cv2.boundingRect(largest)
        pad = 5
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(resized.shape[1], x + w + pad), min(resized.shape[0], y + h + pad)

        cropped = resized[y1:y2, x1:x2]
        stage_images.append(cropped)
        stage_labels.append('Crop')

        # ===== 4. ENHANCEMENT =====
        enhanced = enhance_image(cropped)
        stage_images.append(enhanced)
        stage_labels.append('Enhancement')

        # ===== 5. FINAL MASK (crop mask) =====
        mask_crop = mask[y1:y2, x1:x2]
        final = enhanced.copy()
        for c in range(3):
            final[:, :, c][mask_crop == 0] = 0

        stage_images.append(final)
        stage_labels.append('Final')

        name_base = f"ayam{counter}.{label}"

        cv2.imwrite(os.path.join(folder_final, f"{name_base}_final.png"), final)
        cv2.imwrite(os.path.join(folder_enhancement, f"{name_base}_enhancement.png"), enhanced)

        # Gabungan
        combine_stages(stage_images, stage_labels,
                       filename,
                       os.path.join(folder_gabungan,
                                    f"{name_base}_gabungan.png"))

        # Histogram
        plot_histogram(final, f"{name_base}", folder_hist)
        plot_hsv_3d(final, f"{name_base}", folder_hsv3d)

        # Fitur
        fitur = extract_color_features(final)
        fitur_data.append([f"{name_base}.png", label] + fitur.tolist())

        # METRICS
        total_pixels = int(final.shape[0] * final.shape[1])
        object_area = int(np.count_nonzero(mask_crop))
        ratio = float(object_area) / float(total_pixels) if total_pixels > 0 else 0.0

        (mean_R, mean_G, mean_B), (std_R, std_G, std_B) = channel_stats(final)
        (mean_H, mean_S, mean_V), (std_H, std_S, std_V) = hsv_channel_stats(final)
        entropy, skewness = histogram_entropy_skewness(final)

        metrics_list.append({
            "filename": f"{name_base}.png",
            "label": label,
            "total_pixels": total_pixels,
            "object_area": object_area,
            "ratio": ratio,
            "mean_R": mean_R,
            "mean_G": mean_G,
            "mean_B": mean_B,
            "std_R": std_R,
            "std_G": std_G,
            "std_B": std_B,
            "mean_H": mean_H,
            "mean_S": mean_S,
            "mean_V": mean_V,
            "std_H": std_H,
            "std_S": std_S,
            "std_V": std_V,
            "hist_entropy": entropy,
            "hist_skewness": skewness
        })

        print(f"[✅] {name_base}.png selesai diproses")
        counter += 1

    print(f"\n🎯 SEMUA GAMBAR {label} SELESAI!\n")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "dataset")

    # 🎯 Fokus hanya folder train
    train_dir = os.path.join(dataset_dir, "train")
    hasil_dir = os.path.join(base_dir, "hasil_preprocessing_train")

    fitur_data = []
    metrics = []

    folders = {
        "JANTAN": (os.path.join(train_dir, "JANTAN"),
                   os.path.join(hasil_dir, "JANTAN")),
        "BETINA": (os.path.join(train_dir, "BETINA"),
                   os.path.join(hasil_dir, "BETINA")),
    }

    for gender, (in_dir, out_dir) in folders.items():
        print(f"\n=== Proses anak ayam {gender} (TRAIN) ===")
        segment_crop_enhance_resize(in_dir, out_dir,
                                    fitur_data, metrics, label=gender)

    if fitur_data:
        csv_path = os.path.join(base_dir, "fitur_warna_ayam_train.csv")
        kolom = ["filename", "label"] + [f"fitur_{i}" for i in range(len(fitur_data[0]) - 2)]
        df_fitur = pd.DataFrame(fitur_data, columns=kolom)
        df_fitur.to_csv(csv_path, index=False)
        print(f"📊 Ekstraksi fitur selesai! -> {csv_path}")

    if metrics:
        df_metrics = pd.DataFrame(metrics)
        excel_path = os.path.join(base_dir, "preprocessing_metrics_train.xlsx")
        df_metrics.to_excel(excel_path, index=False)
        print(f"📈 Metrics tersimpan -> {excel_path}")

    print("\n🎉 Semua preprocessing TRAIN selesai! ✔")
