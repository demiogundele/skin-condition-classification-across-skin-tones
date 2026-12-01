# ============================================================
# CSC211 - Skin condition classifier
# Frozen DINOv2 embeddings + logistic regression, 5-fold stratified CV
# ============================================================

# ---- Imports, Drive, data loading ----
import io, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf   # only used to read images from GCS
from tensorflow import keras
from PIL import Image
import joblib

from google.colab import drive
drive.mount('/content/drive')

os.chdir('/content/drive/MyDrive/CSC211 Course Project/Training Data - CSC211 Course Project')
print(os.getcwd())
print(os.listdir())

keras.utils.set_random_seed(42)

# Labels are in a fixed order and we use these everywhere
LABELS = ["Eczema", "Insect Bite", "Folliculitis"]
label_to_id = {label: idx for idx, label in enumerate(LABELS)}

df_pool = pd.read_csv("training_pool.csv")
df_pool["image_1_path"] = df_pool["image_1_path"].apply(
    lambda p: p if str(p).startswith("gs://") else f"gs://dx-scin-public-data/{str(p).lstrip('/')}")
df_pool["label_id"] = df_pool["dominant_condition"].map(label_to_id)
assert df_pool["label_id"].notna().all()

print(df_pool["dominant_condition"].value_counts())

# quick check that a GCS image can be read
p = df_pool["image_1_path"].iloc[0]
print(p, len(tf.io.read_file(p).numpy()), "bytes")

# ---- CELL 2: load DINOv2 via torch.hub ----
# Selects the compute device, loads the dinov2_vitb14 model in evaluation mode,
# and sets up 224x224 resizing, tensor conversion, and ImageNet normalization.
import torch
import torchvision.transforms as T

EMB_FILE = "X_dinov2_b.npy"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device).eval()

# DINOv2 uses 14x14 patches, so the image size must be a multiple of 14 (224 = 16*14)
preprocess = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

# ---- CELL 3: extract embeddings ----
# Extracts L2-normalized 768-dimensional DINOv2 embeddings
# from GCS images and runs a train/validation experiment with a class-weighted Keras head.

def load_pil(path):
    raw = tf.io.read_file(path).numpy()
    return Image.open(io.BytesIO(raw)).convert("RGB")

@torch.no_grad()
def embed(paths, bs=16):
    feats = []
    for i in range(0, len(paths), bs):
        batch = torch.stack([preprocess(load_pil(p)) for p in paths[i:i + bs]]).to(device)
        feats.append(dino(batch).float().cpu().numpy())   # CLS embedding, 768-d
    return np.concatenate(feats)

if os.path.exists(EMB_FILE):
    X = np.load(EMB_FILE)
    print("loaded cached embeddings")
else:
    X = embed(df_pool["image_1_path"].values)
    np.save(EMB_FILE, X)

X = X / np.linalg.norm(X, axis=1, keepdims=True)
y = df_pool["label_id"].values
print(X.shape, y.shape) # expect (336, 768)

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
w = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y[tr])
cw = dict(enumerate(w))

head = keras.Sequential([
    keras.layers.Input(shape=(X.shape[1],)),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(3, activation="softmax"),
])
head.compile(optimizer=keras.optimizers.Adam(1e-3),
             loss="sparse_categorical_crossentropy",
             metrics=["accuracy"])

history = head.fit(X[tr], y[tr], validation_data=(X[va], y[va]),
                   epochs=100, batch_size=32, class_weight=cw, verbose=0)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(history.history["loss"], label="train")
ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train")
ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout(); plt.show()

# ---- CELL 4: PyTorch 5-Fold CV & Hyperparameter Grid Search (LR & Weight Decay) ----
# Runs a 5-fold stratified grid search over learning rate and weight decay using class-weighted
# cross-entropy and macro recall, then evaluates the best settings with 5-fold CV and Fold 1 train/val plots.
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import itertools

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Convert embeddings and labels to PyTorch tensors
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)

# Compute class weights for imbalanced classes
class_counts = np.bincount(y)
class_weights = len(y) / (len(class_counts) * class_counts)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

# Define hyperparameter grid to search
param_grid = {
    "lr": [1e-4, 1e-3, 1e-2],
    "weight_decay": [0.0, 1e-4, 1e-3, 1e-2]
}

keys, values = zip(*param_grid.items())
grid_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

best_score = -1
best_params = None
search_results = {}

EPOCHS = 60  # fewer epochs during search for speed

print("Starting hyperparameter grid search...")
for params in grid_combinations:
    lr = params["lr"]
    wd = params["weight_decay"]

    fold_scores = []
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, y_tr = X_tensor[tr_idx].to(device), y_tensor[tr_idx].to(device)
        X_va, y_va = X_tensor[va_idx].to(device), y_tensor[va_idx].to(device)

        model = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(768, 3)
        ).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

        for epoch in range(EPOCHS):
            model.train()
            optimizer.zero_grad()
            loss = criterion(model(X_tr), y_tr)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_va).argmax(dim=1)
            cm = confusion_matrix(y_va.cpu().numpy(), preds.cpu().numpy(), labels=[0, 1, 2])
            rec = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
            fold_scores.append(rec.mean())

    mean_recall = np.mean(fold_scores)
    search_results[(lr, wd)] = mean_recall
    print(f"LR: {lr} | Weight Decay (Reg): {wd} -> Mean Macro Recall: {mean_recall:.3f}")

    if mean_recall > best_score:
        best_score = mean_recall
        best_params = params

print(f"\n Best Hyperparameters Found: {best_params} with Macro Recall: {best_score:.3f}")


# ---- Run final cross-validation with best hyperparameters & plot training curves ----
print("\nTraining final 5-fold cross-validation with best parameters...")
best_lr = best_params["lr"]
best_wd = best_params["weight_decay"]

fold_scores = []
all_true, all_pred = [], []
plt.figure(figsize=(14, 5))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    X_tr, y_tr = X_tensor[tr_idx].to(device), y_tensor[tr_idx].to(device)
    X_va, y_va = X_tensor[va_idx].to(device), y_tensor[va_idx].to(device)

    model = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(768, 3)
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=best_lr, weight_decay=best_wd)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    FINAL_EPOCHS = 80
    for epoch in range(FINAL_EPOCHS):
        model.train()
        optimizer.zero_grad()
        out = model(X_tr)
        loss = criterion(out, y_tr)
        loss.backward()
        optimizer.step()

        train_acc = (out.argmax(dim=1) == y_tr).float().mean().item()

        model.eval()
        with torch.no_grad():
            val_out = model(X_va)
            val_loss = criterion(val_out, y_va)
            val_acc = (val_out.argmax(dim=1) == y_va).float().mean().item()

        train_losses.append(loss.item())
        val_losses.append(val_loss.item())
        train_accs.append(train_acc)
        val_accs.append(val_acc)

    val_preds = val_out.argmax(dim=1)
    cm = confusion_matrix(y_va.cpu().numpy(), val_preds.cpu().numpy(), labels=[0, 1, 2])
    rec = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    fold_scores.append(rec.mean())
    print(f"Fold {fold} Macro Recall: {rec.mean():.3f} | Per-class: {dict(zip(LABELS, np.round(rec, 2)))}")

    all_true.extend(y_va.cpu().numpy())
    all_pred.extend(val_preds.cpu().numpy())

    if fold == 1:
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label="Train Loss", alpha=0.8)
        plt.plot(val_losses, label="Val Loss", linestyle="--", alpha=0.8)
        plt.title("Best-Case: Fold 1: Loss Curves (Best Hyperparameters)")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label="Train Acc", alpha=0.8)
        plt.plot(val_accs, label="Val Acc", linestyle="--", alpha=0.8)
        plt.title("Best-Case: Fold 1: Accuracy Curves (Best Hyperparameters)")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()

plt.tight_layout()
plt.show()

cm_pooled = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
print("\nPooled Confusion Matrix:\n", cm_pooled)
print("Pooled Recall:", dict(zip(LABELS, np.round(cm_pooled.diagonal() / cm_pooled.sum(axis=1), 3))))

# ---- CELL 5: Train Final Model on All Data Using Best Hyperparameters & Save ----
# Trains a PyTorch head on all training embeddings using the best hyperparameters from
# Cell 4 and saves the weights to "dinov2_pytorch_head.pt"
final_model = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(768, 3)
).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
# Automatically using the best hyperparameters found from Cell 4's grid search
optimizer = optim.Adam(
    final_model.parameters(),
    lr=best_params["lr"],
    weight_decay=best_params["weight_decay"]
)

FINAL_EPOCHS = 60
print(f"Training final model on all data using LR: {best_params['lr']} and Weight Decay: {best_params['weight_decay']}...")

final_model.train()
for epoch in range(FINAL_EPOCHS):
    optimizer.zero_grad()
    out = final_model(X_tensor.to(device))
    loss = criterion(out, y_tensor.to(device))
    loss.backward()
    optimizer.step()

# Save final PyTorch model weights
torch.save(final_model.state_dict(), "dinov2_pytorch_head.pt")
print("Saved final model weights to dinov2_pytorch_head.pt")
