import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from collections import Counter
from sklearn.metrics import balanced_accuracy_score
from transformers import MobileViTModel


# ==============================================================================
# 1. LOSS FUNCTION: FOCAL LOSS (SEM ALPHA)
# ==============================================================================
class FocalLoss(nn.Module):
    """
    Focal Loss para classificação multiclasse.
    Usa CrossEntropy internamente.
    """

    def __init__(self, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# ==============================================================================
# 2. MODELO: MOBILEVIT XX-SMALL + CLASSIFIER
# ==============================================================================
class MViTxxsClsPretrained(nn.Module):
    def __init__(self, num_classes, dropout=0.2):
        super().__init__()
        print("Carregando pesos pré-treinados do MobileViT XX-Small...")

        self.encoder = MobileViTModel.from_pretrained(
            "apple/mobilevit-xx-small"
        ).base_model

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(320, num_classes)

    def forward(self, x):
        enc_out = self.encoder(x)
        features = enc_out.last_hidden_state  # (B, 320, H, W)

        x = self.pool(features)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


def build_model(num_classes: int):
    return MViTxxsClsPretrained(num_classes=num_classes)


# ==============================================================================
# 3. CONFIGURAÇÕES
# ==============================================================================
DATASET_ROOT = "../datasets/RIAWELC_weld_cls"
MODEL_SAVE_NAME = "best_mobilevit_xxs_isic.pth"

IMG_SIZE = 256
BATCH_SIZE = 32
EPOCHS = 60
LR = 2e-4
WEIGHT_DECAY = 0.05
NUM_WORKERS = 4
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==============================================================================
# 4. REPRODUTIBILIDADE
# ==============================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


set_seed(SEED)


# ==============================================================================
# 5. DATASETS & DATALOADERS
# ==============================================================================
print(f"Configurando dados de: {DATASET_ROOT}")

train_tf = transforms.Compose(
    [
        transforms.Resize((280, 280)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

val_tf = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

train_dir = os.path.join(DATASET_ROOT, "train")
val_dir = os.path.join(DATASET_ROOT, "val")

if not os.path.exists(train_dir):
    raise FileNotFoundError(f"Pasta de treino não encontrada: {train_dir}")

train_dataset = datasets.ImageFolder(train_dir, transform=train_tf)
val_dataset = datasets.ImageFolder(val_dir, transform=val_tf)

class_names = train_dataset.classes
num_classes = len(class_names)
print(f"Classes detectadas: {class_names}")

# ------------------------------------------------------------------------------
# WeightedRandomSampler (balanceamento de batches)
# ------------------------------------------------------------------------------
train_targets = train_dataset.targets
counts = Counter(train_targets)
print("Contagem por classe (Treino):", dict(counts))

sampler_weights = [1.0 / counts[t] for t in train_targets]
sampler = WeightedRandomSampler(
    sampler_weights,
    num_samples=len(sampler_weights),
    replacement=True,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)


# ==============================================================================
# 6. MODELO, LOSS, OTIMIZADOR, SCHEDULER
# ==============================================================================
print(f"\nConstruindo modelo no device: {DEVICE}")

model = build_model(num_classes=num_classes).to(DEVICE)

criterion = FocalLoss(gamma=2.0)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=6,
)


# ==============================================================================
# 7. LOOP DE TREINAMENTO
# ==============================================================================
best_bal_acc = 0.0
print("\nIniciando treinamento...\n")

for epoch in range(1, EPOCHS + 1):
    # -------------------- TRAIN --------------------
    model.train()
    train_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ------------------ VALIDATION ------------------
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            logits = model(x)
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(y.numpy())

    bal_acc = balanced_accuracy_score(y_true, y_pred)
    current_lr = optimizer.param_groups[0]["lr"]
    scheduler.step(bal_acc)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"LR: {current_lr:.2e} | "
        f"Loss: {train_loss:.4f} | "
        f"Val B-Acc: {bal_acc:.4f}"
    )

    if bal_acc > best_bal_acc:
        best_bal_acc = bal_acc
        torch.save(model.state_dict(), MODEL_SAVE_NAME)
        print(f"    -> [SALVO] Novo recorde! (B-Acc: {best_bal_acc:.4f})")


# ==============================================================================
# 8. FINAL
# ==============================================================================
print("\n" + "=" * 50)
print("TREINAMENTO CONCLUÍDO")
print(f"Melhor Balanced Accuracy: {best_bal_acc:.4f}")
print(f"Modelo salvo em: {MODEL_SAVE_NAME}")
