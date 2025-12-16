import cv2
import os
import numpy as np
from tqdm import tqdm

# === AUGMENTASI TERSTRUKTUR ===
def create_augmented(img):
    return {
        "flip": cv2.flip(img, 1),
        
        "rot_plus": cv2.warpAffine(
            img,
            cv2.getRotationMatrix2D((img.shape[1]//2, img.shape[0]//2), 10, 1.0),
            (img.shape[1], img.shape[0])
        ),

        "rot_minus": cv2.warpAffine(
            img,
            cv2.getRotationMatrix2D((img.shape[1]//2, img.shape[0]//2), -10, 1.0),
            (img.shape[1], img.shape[0])
        ),

        "bright_plus": np.clip(img * 1.1, 0, 255).astype(np.uint8),
        "bright_minus": np.clip(img * 0.9, 0, 255).astype(np.uint8),

        "blur": cv2.GaussianBlur(img, (5,5), 0),

        "noise": cv2.add(
            img, 
            np.random.normal(0, 5, img.shape).astype(np.uint8)
        )
    }

# === PROSES AUGMENTASI PER KELAS ===
def augment_dataset(input_folder, output_folder, target_count=500):

    # Semua jenis folder augmentasi
    aug_types = ["original", "flip", "rot_plus", "rot_minus",
                 "bright_plus", "bright_minus", "blur", "noise"]

    # Buat struktur folder
    for aug in aug_types:
        os.makedirs(os.path.join(output_folder, aug), exist_ok=True)

    # Ambil file original
    files = [f for f in os.listdir(input_folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    print(f"\n📁 Folder input: {input_folder}")
    print(f"📷 Jumlah gambar asli: {len(files)}")

    if len(files) == 0:
        print("❌ Folder kosong!")
        return

    # Hitung kebutuhan
    needed = target_count - len(files)
    aug_per_image = int(np.ceil(needed / len(files)))

    print(f"🎯 Target final: {target_count} per kelas")
    print(f"➕ Tambahan diperlukan: {needed}")
    print(f"🔁 Augmentasi per gambar: {aug_per_image}\n")

    counter = 1

    # === SIMPAN ORIGINAL DULU ===
    for f in files:
        img = cv2.imread(os.path.join(input_folder, f))
        save_name = f"ayam{counter:03d}_original.png"
        cv2.imwrite(os.path.join(output_folder, "original", save_name), img)
        counter += 1

    # === BUAT AUGMENTASI TERSTRUKTUR SAMPAI 500 ===
    pbar = tqdm(total=needed, desc="Augmenting")

    for f in files:
        img = cv2.imread(os.path.join(input_folder, f))
        aug_dict = create_augmented(img)

        for aug_name, aug_img in aug_dict.items():
            if counter > target_count:
                break

            save_name = f"ayam{counter:03d}_{aug_name}.png"
            save_path = os.path.join(output_folder, aug_name, save_name)

            cv2.imwrite(save_path, aug_img)

            counter += 1
            pbar.update(1)

        if counter > target_count:
            break

    pbar.close()

    print(f"✅ Selesai! Total gambar final: {counter - 1}")
    print(f"📂 Output: {output_folder}\n")


# === MAIN ===
if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # input = folder final hasil preprocessing
    input_JANTAN = os.path.join(base_dir, "hasil_preprocessing_train/JANTAN/enhancement")
    input_BETINA = os.path.join(base_dir, "hasil_preprocessing_train/BETINA/enhancement")

    # output folder
    output_JANTAN = os.path.join(base_dir, "augmentasi/JANTAN")
    output_BETINA = os.path.join(base_dir, "augmentasi/BETINA")

    print("\n=== AUGMENTASI KELAS JANTAN ===")
    augment_dataset(input_JANTAN, output_JANTAN, target_count=500)

    print("\n=== AUGMENTASI KELAS BETINA ===")
    augment_dataset(input_BETINA, output_BETINA, target_count=500)
