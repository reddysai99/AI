import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import keras
from keras import layers, models, callbacks, optimizers, regularizers

from sklearn.metrics import classification_report, confusion_matrix


SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR  = os.path.join(BASE_DIR, "archive", "Training")
TEST_DIR   = os.path.join(BASE_DIR, "archive", "Testing")
MODEL_PATH = os.path.join(BASE_DIR, "brain_tumor_model.keras")
CLASS_MAP_PATH = os.path.join(BASE_DIR, "class_names.json")


IMG_SIZE       = 150        
BATCH_SIZE     = 32
EPOCHS         = 50         
LEARNING_RATE  = 3e-4       
WEIGHT_DECAY   = 1e-4
LABEL_SMOOTH   = 0.1        
NUM_CLASSES    = 4
CLASS_NAMES    = ["glioma", "meningioma", "notumor", "pituitary"]

print("=" * 70)
print("  BRAIN TUMOR CLASSIFICATION â€” FINE-TUNED CNN PIPELINE")
print("=" * 70)
print(f"  TensorFlow version : {tf.__version__}")
print(f"  Keras version      : {keras.__version__}")
print(f"  GPU available      : {len(tf.config.list_physical_devices('GPU')) > 0}")
print(f"  Image size         : {IMG_SIZE}x{IMG_SIZE}")
print(f"  Batch size         : {BATCH_SIZE}")
print(f"  Max epochs         : {EPOCHS}")
print(f"  Learning rate      : {LEARNING_RATE}")
print(f"  Label smoothing    : {LABEL_SMOOTH}")
print("=" * 70)


print("\n[1/7] Loading dataset...")

train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.15,
    subset="training",
    seed=SEED,
    shuffle=True
)

val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.15,
    subset="validation",
    seed=SEED,
    shuffle=False
)

test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

discovered_classes = train_ds.class_names
print(f"  Classes found: {discovered_classes}")


assert discovered_classes == CLASS_NAMES, (
    f"Class order mismatch!\n"
    f"  Expected : {CLASS_NAMES}\n"
    f"  Found    : {discovered_classes}\n"
    "  Fix CLASS_NAMES to match the folder alphabetical order."
)


with open(CLASS_MAP_PATH, "w") as f:
    json.dump(CLASS_NAMES, f)
print(f"  Class map saved â†’ {CLASS_MAP_PATH}")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)
test_ds  = test_ds.prefetch(AUTOTUNE)


data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom((-0.15, 0.15)),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomContrast(0.15),
], name="data_augmentation")


def build_brain_tumor_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    x = data_augmentation(x)
    x = layers.Conv2D(32, (3, 3), padding="same",
                      kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same",
                      kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.20)(x)
    x = layers.Conv2D(64, (3, 3), padding="same",
                      kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same",
                      kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)


    x = layers.Conv2D(128, (3, 3), padding="same",
                      kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same",
                      kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Conv2D(256, (3, 3), padding="same",
                      kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(256, (3, 3), padding="same",
                      kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)

    x = layers.Dense(128, kernel_regularizer=regularizers.l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return models.Model(inputs, outputs, name="BrainTumorCNN_v2")


print("\n[2/7] Building CNN architecture...")
model = build_brain_tumor_cnn()

model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTH),
    metrics=["accuracy"]
)

model.summary()

total_params = model.count_params()
print(f"\n  Total parameters: {total_params:,}")


print("\n[3/7] Configuring training callbacks...")

training_callbacks = [
    callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    callbacks.EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
        verbose=1
    ),
    
    callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1
    ),
]


print("\n[4/7] Starting training...\n")

history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,
    callbacks=training_callbacks,
    verbose=1
)

print("\n  Training complete!")


print("\n[5/7] Generating training history plots...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Brain Tumor CNN â€” Training History (Fine-Tuned)", fontsize=16, fontweight="bold")

# Accuracy plot
axes[0].plot(history.history["accuracy"],     label="Train Accuracy", linewidth=2, color="#2196F3")
axes[0].plot(history.history["val_accuracy"],  label="Val Accuracy",   linewidth=2, color="#FF5722")
axes[0].set_title("Model Accuracy", fontsize=14)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend(fontsize=12)
axes[0].grid(True, alpha=0.3)

# Loss plot
axes[1].plot(history.history["loss"],     label="Train Loss", linewidth=2, color="#2196F3")
axes[1].plot(history.history["val_loss"],  label="Val Loss",   linewidth=2, color="#FF5722")
axes[1].set_title("Model Loss", fontsize=14)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend(fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(BASE_DIR, "training_history.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved â†’ {plot_path}")


print("\n[6/7] Evaluating model on test set...")
best_model = keras.saving.load_model(MODEL_PATH)

test_loss, test_accuracy = best_model.evaluate(test_ds, verbose=0)
print(f"\n  +-------------------------------------+")
print(f"  |  TEST ACCURACY : {test_accuracy:.4f} ({test_accuracy*100:.2f}%)  |")
print(f"  |  TEST LOSS     : {test_loss:.4f}              |")
print(f"  +-------------------------------------+")

y_pred_list = []
y_true_list = []

for images, labels in test_ds:
    preds = best_model.predict(images, verbose=0)
    y_pred_list.append(np.argmax(preds, axis=1))
    y_true_list.append(np.argmax(labels.numpy(), axis=1))

y_pred = np.concatenate(y_pred_list)
y_true = np.concatenate(y_true_list)

print("\n  Classification Report:")
print("-" * 60)
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
print(report)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, linecolor="gray")
plt.title("Confusion Matrix â€” Brain Tumor Classification (Fine-Tuned)", fontsize=14, fontweight="bold")
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.tight_layout()
cm_path = os.path.join(BASE_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Confusion matrix saved â†’ {cm_path}")

print("\n" + "=" * 70)
print("  [7/7] PIPELINE COMPLETE")
print("=" * 70)
print(f"  Saved model         : {MODEL_PATH}")
print(f"  Class map           : {CLASS_MAP_PATH}")
print(f"  Training plots      : {plot_path}")
print(f"  Confusion matrix    : {cm_path}")
print(f"  Final test accuracy : {test_accuracy*100:.2f}%")
print("=" * 70)


