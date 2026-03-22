import os
import csv
import time
import torch
import torch.nn as nn
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    matthews_corrcoef,
)
from transformers import MobileViTModel
import matplotlib.pyplot as plt
import seaborn as sns


# ==============================================================================
# 1. MODELO
# ==============================================================================
class MViTxxsClsPretrained(nn.Module):
    def __init__(self, num_classes, dropout=0.2):
        super().__init__()
        self.encoder = MobileViTModel.from_pretrained(
            "apple/mobilevit-xx-small"
        ).base_model
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(320, num_classes)

    def forward(self, x):
        enc_out = self.encoder(x)
        x = self.pool(enc_out.last_hidden_state)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.fc(x)


# ==============================================================================
# 2. CONFIGURAÇÕES
# ==============================================================================
DATASET_ROOT = "../datasets/RIAWELC_weld_cls"
MODEL_PATH = "best_mobilevit_xxs_isic.pth"
OUTPUT_DIR = "test_results_mobilevit_xxs"

IMG_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 4
BOOTSTRAP_ITERS = 1000
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

np.random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================================================================
# 3. DATASET DE TESTE
# ==============================================================================
test_tf = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

test_dir = os.path.join(DATASET_ROOT, "test")
test_dataset = datasets.ImageFolder(test_dir, transform=test_tf)
class_names = test_dataset.classes
num_classes = len(class_names)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

print(f"Classes: {class_names}")
print(f"Total de imagens (teste): {len(test_dataset)}")


# ==============================================================================
# 4. CARREGA MODELO
# ==============================================================================
model = MViTxxsClsPretrained(num_classes=num_classes).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()


# ==============================================================================
# 5. INFERÊNCIA + TEMPO
# ==============================================================================
y_true, y_pred, y_prob = [], [], []
batch_times = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        logits = model(x)
        probs = torch.softmax(logits, dim=1)

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        batch_times.append(t1 - t0)

        preds = torch.argmax(probs, dim=1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(y.numpy())
        y_prob.extend(probs.cpu().numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

batch_times = np.array(batch_times)
time_per_sample = batch_times / BATCH_SIZE
avg_time_ms = time_per_sample.mean() * 1000
std_time_ms = time_per_sample.std(ddof=1) * 1000
throughput = 1000.0 / avg_time_ms


# ==============================================================================
# 6. MÉTRICAS PONTUAIS
# ==============================================================================
acc = accuracy_score(y_true, y_pred)
bal_acc = balanced_accuracy_score(y_true, y_pred)
mcc = matthews_corrcoef(y_true, y_pred)

precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
    y_true, y_pred, average="macro"
)

cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=class_names, digits=4)


# ==============================================================================
# 7. BOOTSTRAP DAS MÉTRICAS (DESVIO PADRÃO)
# ==============================================================================
acc_bs, bal_acc_bs, mcc_bs, f1_bs = [], [], [], []

n = len(y_true)

for _ in range(BOOTSTRAP_ITERS):
    idx = np.random.choice(n, n, replace=True)
    yt = y_true[idx]
    yp = y_pred[idx]

    acc_bs.append(accuracy_score(yt, yp))
    bal_acc_bs.append(balanced_accuracy_score(yt, yp))
    mcc_bs.append(matthews_corrcoef(yt, yp))

    _, _, f1_tmp, _ = precision_recall_fscore_support(
        yt, yp, average="macro", zero_division=0
    )
    f1_bs.append(f1_tmp)

acc_bs = np.array(acc_bs)
bal_acc_bs = np.array(bal_acc_bs)
mcc_bs = np.array(mcc_bs)
f1_bs = np.array(f1_bs)


# ==============================================================================
# 8. RELATÓRIO .TXT
# ==============================================================================
txt_path = os.path.join(OUTPUT_DIR, "classification_report.txt")

with open(txt_path, "w") as f:
    f.write("=== TEST RESULTS – MobileViT XX-Small ===\n\n")

    f.write("=== Overall Metrics (mean ± std, bootstrap) ===\n")
    f.write(f"Accuracy          : {acc_bs.mean():.4f} ± {acc_bs.std(ddof=1):.4f}\n")
    f.write(
        f"Balanced Accuracy : {bal_acc_bs.mean():.4f} ± {bal_acc_bs.std(ddof=1):.4f}\n"
    )
    f.write(f"MCC               : {mcc_bs.mean():.4f} ± {mcc_bs.std(ddof=1):.4f}\n")
    f.write(f"F1-score (Macro)  : {f1_bs.mean():.4f} ± {f1_bs.std(ddof=1):.4f}\n\n")

    f.write("=== Inference Performance ===\n")
    f.write(f"Time/sample       : {avg_time_ms:.4f} ± {std_time_ms:.4f} ms\n")
    f.write(f"Throughput        : {throughput:.2f} samples/s\n\n")

    f.write("=== Classification Report (point estimate) ===\n")
    f.write(report)
    f.write("\n=== Confusion Matrix ===\n")
    f.write(str(cm))

print(f"Relatório salvo em: {txt_path}")


# ==============================================================================
# 9. MATRIZ DE CONFUSÃO (PLOT)
# ==============================================================================
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix – MobileViT XX-Small")
plt.tight_layout()

cm_plot_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_plot_path, dpi=300)
plt.close()


# ==============================================================================
# 10. CSV PARA TESTES ESTATÍSTICOS
# ==============================================================================
csv_path = os.path.join(OUTPUT_DIR, "test_predictions.csv")

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    header = ["image_path", "true_label", "pred_label"]
    for c in class_names:
        header.append(f"prob_{c}")
    writer.writerow(header)

    for path, true, pred, probs in zip(test_dataset.samples, y_true, y_pred, y_prob):
        row = [path[0], class_names[true], class_names[pred]]
        row.extend(probs.tolist())
        writer.writerow(row)

print(f"CSV salvo em: {csv_path}")


# ==============================================================================
# 11. RESUMO FINAL
# ==============================================================================
print("\n================ TESTE CONCLUÍDO ================")
print(f"Accuracy (±std)          : {acc_bs.mean():.4f} ± {acc_bs.std(ddof=1):.4f}")
print(
    f"Balanced Accuracy (±std): {bal_acc_bs.mean():.4f} ± {bal_acc_bs.std(ddof=1):.4f}"
)
print(f"MCC (±std)               : {mcc_bs.mean():.4f} ± {mcc_bs.std(ddof=1):.4f}")
print(f"F1 Macro (±std)          : {f1_bs.mean():.4f} ± {f1_bs.std(ddof=1):.4f}")
print("=================================================")
