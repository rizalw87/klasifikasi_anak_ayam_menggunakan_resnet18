import os
from PIL import Image

# === NONAKTIFKAN BATAS PERINGATAN GAMBAR BESAR ===
Image.MAX_IMAGE_PIXELS = None

BASE_DATASET = "dataset"                    # folder utama
OUTPUT_BASE = "dataset_resized"             # folder hasil resize
TARGET_SIZE = (224, 224)                    # ukuran standar

def process_split(split_name):
    input_dir = os.path.join(BASE_DATASET, split_name)
    output_dir = os.path.join(OUTPUT_BASE, split_name)

    if not os.path.exists(input_dir):
        print(f"⚠ Folder {input_dir} tidak ditemukan, dilewati...")
        return

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n====== Memproses folder: {split_name.upper()} ======")

    for kategori in os.listdir(input_dir):
        kategori_path = os.path.join(input_dir, kategori)
        if not os.path.isdir(kategori_path):
            continue

        output_kategori = os.path.join(output_dir, kategori)
        os.makedirs(output_kategori, exist_ok=True)

        print(f"\n📂 Kategori: {kategori}")
        count = 1

        for filename in os.listdir(kategori_path):
            file_path = os.path.join(kategori_path, filename)

            try:
                img = Image.open(file_path).convert("RGB")
                img = img.resize(TARGET_SIZE)

                # Format nama file baru
                new_name = f"ayam{count}_{split_name}.{kategori.lower()}.jpg"
                output_path = os.path.join(output_kategori, new_name)

                img.save(output_path, "JPEG")
                print(f"✅ {filename} -> {new_name}")
                count += 1

            except Exception as e:
                print(f"⚠ Gagal proses {filename}: {e}")

if __name__ == "__main__":
    process_split("test")
    process_split("val")
    print("\n🎉 Semua proses resize selesai!")
