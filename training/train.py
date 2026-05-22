"""
Real-Time Human Emotion Recognition System
Training Pipeline — train.py

Usage:
    python training/train.py --model cnn --epochs 50 --batch 64
    python training/train.py --model mobilenet --epochs 30 --batch 32 --fine-tune
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger
)
from sklearn.metrics import classification_report, confusion_matrix

# Local imports
sys.path.append(str(Path(__file__).parent.parent))
from models.emotion_cnn import (
    build_custom_cnn, build_mobilenet_model, build_resnet_model,
    compile_model, EMOTION_LABELS, NUM_CLASSES
)

# ─── Paths ───────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "dataset" / "fer2013"
MODELS_DIR = ROOT / "models" / "saved"
LOGS_DIR   = ROOT / "models" / "logs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Data loading from FER2013 CSV
# ─────────────────────────────────────────────────────────────
def load_fer2013(csv_path: str, img_size: int = 48):
    """
    Parse the FER2013 CSV (columns: emotion, pixels, Usage).
    Returns (X_train, y_train), (X_val, y_val), (X_test, y_test)
    as float32 numpy arrays normalised to [0, 1].
    """
    print(f"[DATA] Loading FER2013 from {csv_path} …")
    df = pd.read_csv(csv_path)

    def row_to_image(pixel_str):
        arr = np.array(pixel_str.split(), dtype=np.float32)
        return arr.reshape(img_size, img_size, 1) / 255.0

    images = np.stack(df['pixels'].apply(row_to_image).values)
    labels = tf.keras.utils.to_categorical(df['emotion'].values, NUM_CLASSES)

    train_mask = df['Usage'] == 'Training'
    val_mask   = df['Usage'] == 'PublicTest'
    test_mask  = df['Usage'] == 'PrivateTest'

    return (
        (images[train_mask], labels[train_mask]),
        (images[val_mask],   labels[val_mask]),
        (images[test_mask],  labels[test_mask])
    )


def load_from_directory(data_dir: str, img_size: int = 48):
    """
    Alternative loader when images are organised in subfolders:
    dataset/fer2013/train/<emotion>/  and  dataset/fer2013/test/<emotion>/
    """
    train_dir = Path(data_dir) / "train"
    test_dir  = Path(data_dir) / "test"

    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        validation_split=0.15
    )
    test_gen = ImageDataGenerator(rescale=1./255)

    train_ds = train_gen.flow_from_directory(
        train_dir, target_size=(img_size, img_size),
        color_mode='grayscale', batch_size=64,
        class_mode='categorical', subset='training', shuffle=True
    )
    val_ds = train_gen.flow_from_directory(
        train_dir, target_size=(img_size, img_size),
        color_mode='grayscale', batch_size=64,
        class_mode='categorical', subset='validation', shuffle=False
    )
    test_ds = test_gen.flow_from_directory(
        test_dir, target_size=(img_size, img_size),
        color_mode='grayscale', batch_size=64,
        class_mode='categorical', shuffle=False
    )
    return train_ds, val_ds, test_ds


# ─────────────────────────────────────────────────────────────
# Augmentation pipeline (for numpy arrays)
# ─────────────────────────────────────────────────────────────
def get_augmenter():
    return ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.15,
        shear_range=0.1,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────
def train(model_type: str = 'cnn', epochs: int = 50, batch_size: int = 64,
          fine_tune: bool = False, data_source: str = 'csv'):

    run_name = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ckpt_path = MODELS_DIR / f"{run_name}_best.keras"
    log_path  = LOGS_DIR / run_name

    print(f"\n{'='*60}")
    print(f"  Training: {model_type.upper()}  |  Run: {run_name}")
    print(f"{'='*60}\n")

    # ── Build model ──────────────────────────────────────────
    if model_type == 'cnn':
        model = build_custom_cnn()
        img_size = 48
    elif model_type == 'mobilenet':
        model = build_mobilenet_model()
        img_size = 96
    elif model_type == 'resnet':
        model = build_resnet_model()
        img_size = 128
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    compile_model(model, learning_rate=1e-3)
    model.summary()

    # ── Data ─────────────────────────────────────────────────
    csv_path = DATA_DIR / "fer2013.csv"
    if csv_path.exists() and data_source == 'csv':
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = \
            load_fer2013(str(csv_path), img_size=img_size if img_size == 48 else img_size)

        # Resize if needed for transfer learning
        if img_size != 48:
            print(f"[DATA] Resizing 48→{img_size} and converting to RGB …")
            X_train = _resize_to_rgb(X_train, img_size)
            X_val   = _resize_to_rgb(X_val,   img_size)
            X_test  = _resize_to_rgb(X_test,  img_size)

        aug = get_augmenter()
        train_ds = aug.flow(X_train, y_train, batch_size=batch_size)
        val_data = (X_val, y_val)
        steps_per_epoch = len(X_train) // batch_size
    else:
        train_ds, val_data, _ = load_from_directory(DATA_DIR, img_size)
        steps_per_epoch = len(train_ds)

    # ── Callbacks ────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor='val_accuracy', save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy', patience=12,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5,
            min_lr=1e-6, verbose=1
        ),
        TensorBoard(log_dir=str(log_path), histogram_freq=1),
        CSVLogger(str(MODELS_DIR / f"{run_name}_history.csv")),
    ]

    # ── Phase 1 training ─────────────────────────────────────
    print("\n[TRAIN] Phase 1 — Feature extraction …")
    history = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=val_data,
        callbacks=callbacks,
        verbose=1,
        class_weight=_compute_class_weights(y_train if 'X_train' in dir() else None)
    )

    # ── Phase 2: fine-tuning (transfer learning only) ────────
    if fine_tune and model_type in ('mobilenet', 'resnet'):
        print("\n[TRAIN] Phase 2 — Fine-tuning …")
        model.enable_fine_tuning()
        compile_model(model, learning_rate=1e-5)
        model.fit(
            train_ds,
            steps_per_epoch=steps_per_epoch,
            epochs=20,
            validation_data=val_data,
            callbacks=callbacks,
            verbose=1
        )

    # ── Evaluation ───────────────────────────────────────────
    print("\n[EVAL] Evaluating on test set …")
    if 'X_test' in dir():
        results = model.evaluate(X_test, y_test, verbose=0)
        y_pred  = np.argmax(model.predict(X_test), axis=1)
        y_true  = np.argmax(y_test, axis=1)
    else:
        _, _, test_ds = load_from_directory(DATA_DIR, img_size)
        results   = model.evaluate(test_ds, verbose=0)
        y_pred    = np.argmax(model.predict(test_ds), axis=1)
        y_true    = test_ds.classes

    print(f"\nTest Accuracy : {results[1]*100:.2f}%")
    print(f"Test Precision: {results[2]*100:.2f}%")
    print(f"Test Recall   : {results[3]*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=EMOTION_LABELS))

    _plot_results(history, y_true, y_pred, run_name)

    # Save final model in SavedModel format (for TFLite / ONNX export)
    final_path = MODELS_DIR / f"{run_name}_final.keras"
    model.save(str(final_path))
    print(f"\n[SAVE] Model saved → {final_path}")

    return model, history


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _resize_to_rgb(X: np.ndarray, size: int) -> np.ndarray:
    import cv2
    out = []
    for img in X:
        resized = cv2.resize(img.squeeze(), (size, size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        out.append(rgb)
    return np.array(out, dtype=np.float32)


def _compute_class_weights(y_train):
    if y_train is None:
        return None
    from sklearn.utils.class_weight import compute_class_weight
    y_ints = np.argmax(y_train, axis=1)
    weights = compute_class_weight('balanced', classes=np.arange(NUM_CLASSES), y=y_ints)
    return dict(enumerate(weights))


def _plot_results(history, y_true, y_pred, run_name):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Training Results — {run_name}", fontsize=14)

    # Accuracy
    axes[0].plot(history.history['accuracy'],     label='Train Acc')
    axes[0].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0].set_title('Accuracy'); axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history['loss'],     label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Loss'); axes[1].legend(); axes[1].grid(alpha=0.3)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    sns.heatmap(cm, annot=True, fmt='.2f', ax=axes[2],
                xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS,
                cmap='Blues')
    axes[2].set_title('Normalised Confusion Matrix')
    axes[2].set_xlabel('Predicted'); axes[2].set_ylabel('True')

    plt.tight_layout()
    out_path = MODELS_DIR / f"{run_name}_results.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches='tight')
    print(f"[PLOT] Saved → {out_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train emotion recognition model')
    parser.add_argument('--model',     default='cnn',   choices=['cnn', 'mobilenet', 'resnet'])
    parser.add_argument('--epochs',    type=int, default=50)
    parser.add_argument('--batch',     type=int, default=64)
    parser.add_argument('--fine-tune', action='store_true')
    parser.add_argument('--data',      default='csv', choices=['csv', 'dir'])
    args = parser.parse_args()

    train(
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        fine_tune=args.fine_tune,
        data_source=args.data
    )
