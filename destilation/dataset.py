"""
dataset.py — Pipeline tf.data para os recortes 96x96 do CropAndWeed (CropsOrWeed9).

Os recortes são gerados por prepare_crops.py (1 planta central por recorte,
split por sessão de gravação). Este módulo:
    - lê data/crops/index.csv
    - treino: amostragem suavizada por classe (SAMPLING_POWER) + augmentation
    - val/teste: distribuição natural, sem augmentation (avaliação honesta)

As imagens saem como float32 em [0, 255]. A normalização do MobileNetV2
está dentro do modelo, então a ESP32 só precisa entregar RGB 0-255.
"""

import os
import csv
import random
import collections
from typing import Tuple, Dict, List

import numpy as np
import tensorflow as tf

from config import (
    CROPS_DIR, CLASS_NAMES, NUM_CLASSES, IMG_SIZE, BATCH_SIZE,
    TRAIN_RATIO, VAL_RATIO, RANDOM_SEED, SAMPLING_POWER, CROP_SAVE_HW,
)

_SQUARE = CROP_SAVE_HW[0] == CROP_SAVE_HW[1]


# ──────────────────────────────────────────────────────────────
# 1. Split por sessão (usado por prepare_crops.py)
# ──────────────────────────────────────────────────────────────

def _session_key(img_path: str) -> str:
    """Extrai a chave de sessão, ex.: 'ave-0035' ou 'vwg-1291'."""
    name = os.path.basename(img_path)           # "ave-0035-0002.jpg"
    parts = name.split("-")                     # ["ave", "0035", "0002.jpg"]
    return f"{parts[0]}-{parts[1]}"


def split_by_session(
    samples: List[Tuple[str, object]],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float   = VAL_RATIO,
    seed: int          = RANDOM_SEED,
) -> Tuple[List, List, List]:
    """
    Agrupa amostras por sessão e distribui sessões inteiras entre
    treino / validação / teste para evitar data leakage.
    """
    session_map: Dict[str, List] = collections.defaultdict(list)
    for sample in samples:
        session_map[_session_key(sample[0])].append(sample)

    sessions = sorted(session_map.keys())
    rng = random.Random(seed)
    rng.shuffle(sessions)

    n = len(sessions)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    def flatten(sess_list):
        result = []
        for s in sess_list:
            result.extend(session_map[s])
        return result

    train = flatten(sessions[:n_train])
    val   = flatten(sessions[n_train:n_train + n_val])
    test  = flatten(sessions[n_train + n_val:])

    print(f"[dataset] Sessoes  -> treino: {n_train} | val: {n_val} | teste: {n - n_train - n_val}")
    print(f"[dataset] Imagens  -> treino: {len(train)} | val: {len(val)} | teste: {len(test)}")
    return train, val, test


# ──────────────────────────────────────────────────────────────
# 2. Índice de recortes
# ──────────────────────────────────────────────────────────────

def load_crop_index() -> Dict[str, List[Tuple[str, int]]]:
    index_path = os.path.join(CROPS_DIR, "index.csv")
    if not os.path.isfile(index_path):
        raise FileNotFoundError(
            f"Índice de recortes não encontrado: {index_path}\n"
            "Execute prepare_crops.py primeiro."
        )
    splits: Dict[str, List[Tuple[str, int]]] = {"train": [], "val": [], "test": []}
    with open(index_path, newline="") as f:
        for row in csv.DictReader(f):
            label = int(row["label"])
            if label < NUM_CLASSES:  # ignora Soil se USE_SOIL_CLASS=False
                splits[row["split"]].append((os.path.join(CROPS_DIR, row["path"]), label))
    return splits


# ──────────────────────────────────────────────────────────────
# 3. Leitura e augmentation
# ──────────────────────────────────────────────────────────────

def _load(img_path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(img_path), channels=3)
    img = tf.ensure_shape(img, (*CROP_SAVE_HW, 3))
    return img, tf.cast(label, tf.int32)


def _augment(img, label):
    """
    Augmentation por imagem (vista de cima, então qualquer rotação/flip é válida):
      - random crop 75-100% do lado, mantendo a proporção (simula variação de
        altura da câmera)
      - quadrado: rotação 90° + flip; retângulo 4:3: flips horizontal e vertical
        (equivalem às simetrias do retângulo; 90° trocaria largura e altura)
      - brilho / contraste / saturação / matiz (luz do campo, sensor OV2640)
    """
    H, W = CROP_SAVE_HW
    h = tf.random.uniform((), int(H * 0.75), H + 1, dtype=tf.int32)
    w = tf.minimum(W, tf.cast(tf.round(tf.cast(h, tf.float32) * (W / H)), tf.int32))
    img = tf.image.random_crop(img, tf.stack([h, w, 3]))
    img = tf.image.resize(img, IMG_SIZE)                       # float32 0-255

    if _SQUARE:
        img = tf.image.rot90(img, k=tf.random.uniform((), 0, 4, dtype=tf.int32))
    else:
        img = tf.image.random_flip_up_down(img)
    img = tf.image.random_flip_left_right(img)

    img = img / 255.0
    img = tf.image.random_brightness(img, 0.2)
    img = tf.image.random_contrast(img, 0.7, 1.3)
    img = tf.image.random_saturation(img, 0.7, 1.3)
    img = tf.image.random_hue(img, 0.03)
    img = tf.clip_by_value(img, 0.0, 1.0) * 255.0
    return img, label


def _resize_eval(img, label):
    return tf.image.resize(img, IMG_SIZE), label


def _make_train_ds(samples: List[Tuple[str, int]], batch_size: int) -> tf.data.Dataset:
    by_class = collections.defaultdict(list)
    for p, c in samples:
        by_class[c].append(p)

    classes = sorted(by_class)
    counts  = np.array([len(by_class[c]) for c in classes], dtype=np.float64)
    weights = counts ** SAMPLING_POWER
    weights = weights / weights.sum()

    print(f"[dataset] Amostragem de treino (SAMPLING_POWER={SAMPLING_POWER}):")
    for c, n, w in zip(classes, counts, weights):
        print(f"  [{c}] {CLASS_NAMES[c]:12s}: n={int(n):6d}  natural={n/counts.sum():6.1%}  amostrado={w:6.1%}")

    class_datasets = []
    for c in classes:
        ds_c = tf.data.Dataset.from_tensor_slices((by_class[c], [c] * len(by_class[c])))
        ds_c = ds_c.map(_load, num_parallel_calls=tf.data.AUTOTUNE).cache()  # uint8 112x112 na RAM
        ds_c = ds_c.shuffle(min(len(by_class[c]), 10000), seed=RANDOM_SEED).repeat()
        class_datasets.append(ds_c)

    ds = tf.data.Dataset.sample_from_datasets(class_datasets, weights=weights.tolist(), seed=RANDOM_SEED)
    ds = ds.take(len(samples))  # 1 época = nº de recortes de treino
    ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _make_eval_ds(samples: List[Tuple[str, int]], batch_size: int) -> tf.data.Dataset:
    paths  = [p for p, _ in samples]
    labels = [c for _, c in samples]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(_resize_eval, num_parallel_calls=tf.data.AUTOTUNE).cache()
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ──────────────────────────────────────────────────────────────
# 4. Interface pública
# ──────────────────────────────────────────────────────────────

def build_datasets(batch_size: int = BATCH_SIZE):
    """
    Retorna:
        train_ds, val_ds, test_ds : tf.data.Dataset  (imagens float32 0-255, labels int32)
        class_counts              : dict {split: Counter{classe: n}}
    """
    splits = load_crop_index()
    class_counts = {s: collections.Counter(c for _, c in v) for s, v in splits.items()}

    print("[dataset] Recortes por classe:")
    print(f"  {'classe':12s} {'treino':>8s} {'val':>8s} {'teste':>8s}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:12s} " + " ".join(f"{class_counts[s][i]:8d}" for s in ("train", "val", "test")))

    train_ds = _make_train_ds(splits["train"], batch_size)
    val_ds   = _make_eval_ds(splits["val"],  batch_size)
    test_ds  = _make_eval_ds(splits["test"], batch_size)
    return train_ds, val_ds, test_ds, class_counts


if __name__ == "__main__":
    tr, vl, te, _ = build_datasets()
    for imgs, labels in tr.take(1):
        print("Batch:", imgs.shape, imgs.dtype, "| min/max:",
              float(tf.reduce_min(imgs)), float(tf.reduce_max(imgs)),
              "| Labels:", labels.numpy()[:16])
