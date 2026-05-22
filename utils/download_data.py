"""
Real-Time Human Emotion Recognition System
Data Utility — download_data.py  +  preprocessing helpers

Run:  python utils/download_data.py
"""

import os
import sys
import json
import zipfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

# ─── Paths ───────────────────────────────────────────────────
ROOT     = Path(__file__).parent.parent
DATA_DIR = ROOT / "dataset"
DATA_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Download helpers
# ─────────────────────────────────────────────────────────────
def download_fer2013_via_kaggle():
    """
    Uses the Kaggle API (requires ~/.kaggle/kaggle.json credentials).
    https://www.kaggle.com/datasets/msambare/fer2013
    """
    try:
        import kaggle
        print("[DOWNLOAD] Downloading FER2013 from Kaggle …")
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            'msambare/fer2013',
            path=str(DATA_DIR / "fer2013"),
            unzip=True
        )
        print("[DOWNLOAD] FER2013 downloaded ✓")
    except ImportError:
        print("[ERROR] kaggle package not found. Run: pip install kaggle")
        print("        Then set up ~/.kaggle/kaggle.json with your API credentials.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Kaggle download failed: {e}")
        _print_manual_instructions()


def _print_manual_instructions():
    print("""
─────────────────────────────────────────────────────────
MANUAL DOWNLOAD INSTRUCTIONS
─────────────────────────────────────────────────────────
1. Go to: https://www.kaggle.com/datasets/msambare/fer2013
2. Click "Download" → save fer2013.zip
3. Unzip to:  dataset/fer2013/
4. Expected structure:
   dataset/
   └── fer2013/
       ├── fer2013.csv          (if CSV version)
       ├── train/               (if folder version)
       │   ├── angry/
       │   ├── disgust/
       │   ├── fear/
       │   ├── happy/
       │   ├── neutral/
       │   ├── sad/
       │   └── surprise/
       └── test/
─────────────────────────────────────────────────────────
""")


# ─────────────────────────────────────────────────────────────
# Preprocessing utilities
# ─────────────────────────────────────────────────────────────
def explore_fer2013_csv(csv_path: str) -> pd.DataFrame:
    """Print basic stats about the FER2013 CSV dataset."""
    df = pd.read_csv(csv_path)
    print(f"\nFER2013 CSV loaded — {len(df):,} samples")
    print(f"Columns: {list(df.columns)}")
    print(f"\nEmotion class distribution:")
    emotion_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    counts = df['emotion'].value_counts().sort_index()
    for i, name in enumerate(emotion_names):
        count = counts.get(i, 0)
        bar   = '█' * (count // 200)
        print(f"  {i} {name:10s}: {count:5d}  {bar}")
    return df


def compute_dataset_stats(df: pd.DataFrame) -> dict:
    """Compute pixel-level mean and std for normalisation."""
    pixels = np.array(
        df['pixels'].apply(lambda s: np.array(s.split(), dtype=np.float32)).tolist()
    )
    return {
        'mean': float(pixels.mean() / 255.0),
        'std':  float(pixels.std()  / 255.0),
        'min':  float(pixels.min()),
        'max':  float(pixels.max()),
    }


def verify_dataset_integrity(data_dir: str) -> bool:
    """Check expected folder/file structure is in place."""
    data_dir = Path(data_dir)
    csv_path = data_dir / "fer2013.csv"
    dir_path = data_dir / "train"

    if csv_path.exists():
        print(f"[OK] Found CSV: {csv_path}")
        return True
    elif dir_path.exists():
        classes = list(dir_path.iterdir())
        print(f"[OK] Found folder dataset with {len(classes)} classes: {[c.name for c in classes]}")
        return True
    else:
        print(f"[MISSING] Dataset not found in {data_dir}")
        _print_manual_instructions()
        return False


def augment_and_preview(img_array: np.ndarray, n: int = 6) -> list:
    """
    Generate N augmented versions of a single face image.
    Returns list of uint8 numpy arrays (48×48).
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    gen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=[0.7, 1.3]
    )
    img   = img_array.reshape(1, 48, 48, 1).astype(np.float32) / 255.0
    imgs  = []
    batch = gen.flow(img, batch_size=1)
    for _ in range(n):
        aug = next(batch)[0]
        imgs.append((aug.squeeze() * 255).astype(np.uint8))
    return imgs


def save_sample_grid(df: pd.DataFrame, output_path: str = "sample_grid.jpg",
                     n_per_class: int = 5):
    """
    Save a grid image showing n_per_class examples per emotion.
    Useful for README / project report.
    """
    emotion_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    rows = []

    for idx, name in enumerate(emotion_names):
        subset = df[df['emotion'] == idx].head(n_per_class)
        row_imgs = []
        for _, row in subset.iterrows():
            img = np.array(row['pixels'].split(), dtype=np.uint8).reshape(48, 48)
            img = cv2.resize(img, (64, 64))
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            # Label
            cv2.putText(img, name[:3], (2, 12), cv2.FONT_HERSHEY_PLAIN, 0.8, (0,255,150), 1)
            row_imgs.append(img)
        rows.append(np.hstack(row_imgs))

    grid = np.vstack(rows)
    cv2.imwrite(output_path, grid)
    print(f"[GRID] Sample grid saved → {output_path}")
    return grid


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Dataset download and preparation')
    p.add_argument('--download',  action='store_true', help='Download FER2013 via Kaggle API')
    p.add_argument('--verify',    action='store_true', help='Verify dataset integrity')
    p.add_argument('--stats',     action='store_true', help='Print dataset statistics')
    p.add_argument('--grid',      action='store_true', help='Save sample image grid')
    args = p.parse_args()

    fer_dir = DATA_DIR / "fer2013"
    csv_path = fer_dir / "fer2013.csv"

    if args.download:
        download_fer2013_via_kaggle()

    if args.verify:
        verify_dataset_integrity(str(fer_dir))

    if args.stats and csv_path.exists():
        df    = explore_fer2013_csv(str(csv_path))
        stats = compute_dataset_stats(df)
        print(f"\nPixel stats: mean={stats['mean']:.4f}, std={stats['std']:.4f}")

    if args.grid and csv_path.exists():
        df = pd.read_csv(str(csv_path))
        save_sample_grid(df, str(ROOT / "static" / "sample_grid.jpg"))

    if not any(vars(args).values()):
        print("Usage: python utils/download_data.py --download --verify --stats")
        _print_manual_instructions()
