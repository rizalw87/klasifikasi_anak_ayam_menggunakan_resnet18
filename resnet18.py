import os
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support, accuracy_score
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from tqdm import tqdm
import pandas as pd
import random

# ================== KONFIGURASI ==================
TRAIN_DIR = "hasil_preprocessing_train"
VAL_DIR = "dataset_resized/val"
TEST_DIR = "dataset_resized/test"
BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-4 #0.0001 (1e-4)
IMG_SIZE = (224, 224)
PATIENCE = 6
OUTPUT_DIR = "output_resnet"
# SEED = 42

# =======================================================
#  ✅ GPU ONLY
# =======================================================
if not torch.cuda.is_available():
    raise SystemError("❌ GPU CUDA tidak tersedia. Program dihentikan (GPU wajib).")

DEVICE = torch.device("cuda")

# # =======================================================
# #  🔒 DETERMINISTIC MODE (Agar hasil tetap / tidak berubah)
# # =======================================================
# random.seed(SEED)
# np.random.seed(SEED)
# torch.manual_seed(SEED)
# torch.cuda.manual_seed_all(SEED)

# torch.backends.cudnn.benchmark = False
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.enabled = True

# =======================================================
#  🚀 NON-DETERMINISTIC MODE (Training lebih cepat dan acak)
# =======================================================
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.enabled = True


# ================== HELPERS ==================
def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

# ================== DATASET ==================
class ChickenDataset(Dataset):
    """
    Membaca gambar dari folder (augmentasi atau testing).
    Mendukung subfolder bertingkat (multi-level).
    """
    def __init__(self, base_dir, class_map=None, transform=None, recursive_levels=3):
        self.img_paths = []
        self.labels = []
        self.transform = transform

        classes = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        classes.sort()

        if class_map is None:
            self.class_map = {cls_name: idx for idx, cls_name in enumerate(classes)}
        else:
            self.class_map = class_map

        for cls_name in classes:
            cls_idx = self.class_map.get(cls_name, None)
            if cls_idx is None:
                continue
            cls_root = os.path.join(base_dir, cls_name)

            for root, dirs, files in os.walk(cls_root):
                for f in files:
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
                        self.img_paths.append(os.path.join(root, f))
                        self.labels.append(cls_idx)

        if len(self.img_paths) == 0:
            print(f"⚠️ Tidak ditemukan gambar di {base_dir}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        label = self.labels[idx]

        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((IMG_SIZE[1], IMG_SIZE[0], 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = cv2.resize(img, IMG_SIZE)

        if self.transform:
            img = self.transform(img)
        else:
            img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0

        return img, label

# ================== TRANSFORM ==================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ================== MAIN ==================
if __name__ == "__main__":
    ensure_dir(OUTPUT_DIR)

    # ------------ LOAD TRAIN DATA ------------
    print("📌 Memuat dataset TRAIN dari:", TRAIN_DIR)
    train_dataset = ChickenDataset(base_dir=TRAIN_DIR, transform=transform)
    if len(train_dataset) == 0:
        raise ValueError(f"❌ Dataset train kosong atau path salah: {TRAIN_DIR}")

    CLASS_MAP = train_dataset.class_map

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True)
    print(f"🟢 Train: {len(train_dataset)} gambar")

    # ------------ LOAD VALIDATION DATA ------------
    print("📌 Memuat dataset VALIDASI dari:", VAL_DIR)
    val_dataset = ChickenDataset(base_dir=VAL_DIR, transform=transform,
                                class_map=CLASS_MAP)
    if len(val_dataset) == 0:
        raise ValueError(f"❌ Dataset val kosong atau path salah: {VAL_DIR}")

    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)
    print(f"🔵 Validation: {len(val_dataset)} gambar")

    # ------------ LOAD TESTING DATA ------------
    print("📌 Memuat dataset TESTING dari:", TEST_DIR)
    test_dataset = ChickenDataset(base_dir=TEST_DIR, transform=transform,
                                 class_map=CLASS_MAP)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=4, pin_memory=True)
    print(f"🧪 Testing: {len(test_dataset)} gambar")

    # ------------------------ MODEL ------------------------
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(CLASS_MAP))

    model = model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"🧮 Total parameters: {total_params:,}")
    print(f"🧮 Trainable parameters: {trainable_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_loss = float("inf")
    best_epoch = -1
    no_improve_count = 0
    best_model_state = None
    best_val_preds = []
    best_val_labels = []

    # ------------------------ TRAINING LOOP ------------------------
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for imgs, labels in loop:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loop.set_postfix(loss=loss.item(), acc=100 * correct / total)

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / total

        # ---------------- Validation ----------------
        model.eval()
        val_running_loss = 0.0
        correct_val = 0
        total_val = 0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * imgs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss = val_running_loss / len(val_loader.dataset)
        val_acc = correct_val / total_val

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"✅ Epoch {epoch+1}/{EPOCHS} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% | Val Loss: {val_loss:.4f}")

        # ---------------- Early Stopping ----------------
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            no_improve_count = 0
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_val_preds = list(val_preds)
            best_val_labels = list(val_labels)
            torch.save(best_model_state, os.path.join(OUTPUT_DIR, "best_model_resnet18.pth"))
            print(f"💾 Best model (epoch {best_epoch}) disimpan.")
        else:
            no_improve_count += 1
            print(f"⏳ No improvement count: {no_improve_count}/{PATIENCE}")

        if no_improve_count >= PATIENCE:
            print("🛑 Early stopping triggered.")
            break

    # ---------------- Load Best Model ----------------
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_model_state.items()})
    model.eval()

    # ---------------- Plot Graph ----------------
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.legend()
    plt.title("Accuracy")

    plt.subplot(1,2,2)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.title("Loss")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "train_val_graph.png"))
    plt.close()

    # ---------------- Confusion Matrix Validation ----------------
    if len(best_val_labels) > 0:
        labels_names = [k for k, v in sorted(CLASS_MAP.items(), key=lambda x: x[1])]

        cm = confusion_matrix(best_val_labels, best_val_preds)
        plt.figure(figsize=(6,6))
        sns.heatmap(cm, annot=True, cmap="Blues", xticklabels=labels_names, yticklabels=labels_names)
        plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_val_best.png"))
        plt.close()

        cls_report = classification_report(best_val_labels, best_val_preds, target_names=labels_names, output_dict=True)

        metrics = {
            "best_epoch": best_epoch,
            "val_loss_best": float(best_val_loss),
            "val_accuracy_best": float(accuracy_score(best_val_labels, best_val_preds)),
            "classification_report": cls_report
        }

        with open(os.path.join(OUTPUT_DIR, "report_validation_best.json"), "w") as f:
            json.dump(metrics, f, indent=4)

    # ---------------- Testing ----------------
    print("\n🔍 Menguji model pada testing dataset...")
    all_test_preds = []
    all_test_labels = []

    with torch.no_grad():
        for imgs, labels in tqdm(test_loader):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)

            all_test_preds.extend(predicted.cpu().numpy())
            all_test_labels.extend(labels.cpu().numpy())

    labels_names = [k for k, v in sorted(CLASS_MAP.items(), key=lambda x: x[1])]
    cls_report_test = classification_report(all_test_labels, all_test_preds, target_names=labels_names, output_dict=True)

    with open(os.path.join(OUTPUT_DIR, "report_test.json"), "w") as f:
        json.dump(cls_report_test, f, indent=4)

    # ---------------- Testing Confusion Matrix ----------------
    print("\n📊 Membuat confusion matrix testing...")

    cm_test = confusion_matrix(all_test_labels, all_test_preds)

    plt.figure(figsize=(6,6))
    sns.heatmap(cm_test, annot=True, cmap="Oranges", xticklabels=labels_names, yticklabels=labels_names)
    plt.title("Confusion Matrix - Testing Dataset")
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_testing.png"))
    plt.close()

    print("📘 Testing selesai. Semua output ada di folder:", OUTPUT_DIR)

    # =============================================================
    #  ✅ TAMBAHAN: EVALUASI LENGKAP TESTING (AKURASI + PRECISION)
    # =============================================================

    print("\n📈 Menyimpan evaluasi lengkap testing...")

    test_accuracy = accuracy_score(all_test_labels, all_test_preds)
    print(f"📌 Test Acc: {test_accuracy*100:.2f}%")

    test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
        all_test_labels, all_test_preds, average=None, labels=range(len(labels_names))
    )

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        all_test_labels, all_test_preds, average="macro"
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        all_test_labels, all_test_preds, average="micro"
    )
    precision_weight, recall_weight, f1_weight, _ = precision_recall_fscore_support(
        all_test_labels, all_test_preds, average="weighted"
    )

    test_metrics_full = {
        "accuracy": float(test_accuracy),
        "per_class_metrics": {
            labels_names[i]: {
                "precision": float(test_precision[i]),
                "recall": float(test_recall[i]),
                "f1_score": float(test_f1[i])
            }
            for i in range(len(labels_names))
        },
        "macro_average": {
            "precision": float(precision_macro),
            "recall": float(recall_macro),
            "f1_score": float(f1_macro)
        },
        "micro_average": {
            "precision": float(precision_micro),
            "recall": float(recall_micro),
            "f1_score": float(f1_micro)
        },
        "weighted_average": {
            "precision": float(precision_weight),
            "recall": float(recall_weight),
            "f1_score": float(f1_weight)
        },
        "confusion_matrix": cm_test.tolist()
    }

    with open(os.path.join(OUTPUT_DIR, "report_test_full.json"), "w") as f:
        json.dump(test_metrics_full, f, indent=4)

    print("📄 Evaluasi lengkap testing disimpan sebagai: report_test_full.json")

    # =============================================================
    #  📘 SIMPAN HASIL TESTING (TRUE / FALSE) KE EXCEL
    # =============================================================

    print("\n📄 Menyimpan hasil TRUE/FALSE ke Excel...")

    test_img_paths = [test_dataset.img_paths[i] for i in range(len(test_dataset))]
    test_filenames = [os.path.basename(p) for p in test_img_paths]

    true_labels_name = [labels_names[l] for l in all_test_labels]
    pred_labels_name = [labels_names[p] for p in all_test_preds]

    correctness = ["TRUE" if t == p else "FALSE" for t, p in zip(all_test_labels, all_test_preds)]

    df_results = pd.DataFrame({
        "filename": test_filenames,
        "true_label": true_labels_name,
        "pred_label": pred_labels_name,
        "correct": correctness
    })

    excel_path = os.path.join(OUTPUT_DIR, "testing_true_false.xlsx")
    df_results.to_excel(excel_path, index=False)

    print(f"📊 File Excel hasil testing disimpan sebagai: {excel_path}")
