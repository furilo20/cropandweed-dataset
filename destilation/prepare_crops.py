"""
prepare_crops.py — Gera o dataset de recortes (1 planta por recorte) a partir
das bounding boxes do CropAndWeed (CropsOrWeed9).

Por que recortes?
    As imagens têm 1920x1088 e a planta mediana tem ~46 px. Reduzir a imagem
    inteira para 96x96 deixa cada planta com ~2-4 px — impossível de classificar.
    Recortando ao redor de cada bbox, a planta ocupa a maior parte do quadro,
    o que também simula a câmera da ESP32-CAM apontada perto do solo.

Estratégia:
    - Recorte quadrado centrado na bbox, lado = max(CROP_CONTEXT * maior_lado, CROP_MIN_SIDE).
      O contexto extra faz plantas vizinhas aparecerem no quadro (como no campo),
      mas o rótulo é sempre o da planta central.
    - Bboxes com label 255 (vegetação sem classe) não geram recortes.
    - Classe "Soil" (opcional): quadrados aleatórios que não tocam nenhuma bbox,
      para o modelo saber dizer "não há planta aqui".
    - Split por SESSÃO de gravação, idêntico ao anterior (sem data leakage).
    - Recortes salvos em CROP_SAVE_SIZE (112 px); o treino faz random crop para 96.

Uso:
    python prepare_crops.py

Saída:
    data/crops/<split>/<classe>/<imagem>_<idx>.jpg
    data/crops/index.csv   (path,label,split)
"""

import os
import sys
import csv
import glob
import random
import collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image

from config import (
    IMAGES_DIR, BBOXES_DIR, CROPS_DIR, CLASS_NAMES, NUM_CLASSES, SOIL_CLASS,
    FALLBACK_LABEL_ID, CROP_CONTEXT, CROP_MIN_SIDE, CROP_SAVE_HW, CROP_ASPECT,
    USE_SOIL_CLASS, SOIL_PER_IMAGE, RANDOM_SEED,
)
from dataset import split_by_session


def _read_bboxes(csv_path: str) -> np.ndarray:
    """Retorna array (N, 7): Left,Top,Right,Bottom,LabelID,StemX,StemY."""
    try:
        d = np.loadtxt(csv_path, delimiter=",", dtype=np.int32, ndmin=2)
    except Exception:
        return np.zeros((0, 7), dtype=np.int32)
    return d if d.size else np.zeros((0, 7), dtype=np.int32)


def _square_box(cx: float, cy: float, side: int, img_w: int, img_h: int):
    """Retângulo de altura `side` e largura side*CROP_ASPECT (quadrado no modelo 96x96),
    centrado em (cx, cy) e deslocado para caber na imagem."""
    h = min(side, img_h, int(img_w / CROP_ASPECT))
    w = int(round(h * CROP_ASPECT))
    left = int(round(cx - w / 2))
    top  = int(round(cy - h / 2))
    left = max(0, min(left, img_w - w))
    top  = max(0, min(top,  img_h - h))
    return left, top, left + w, top + h


def _overlaps_any(box, bboxes: np.ndarray) -> bool:
    l, t, r, b = box
    if bboxes.shape[0] == 0:
        return False
    return bool(np.any(
        (bboxes[:, 0] < r) & (bboxes[:, 2] > l) & (bboxes[:, 1] < b) & (bboxes[:, 3] > t)
    ))


def _save_crop(img: Image.Image, box, out_path: str) -> None:
    crop = img.crop(box).resize((CROP_SAVE_HW[1], CROP_SAVE_HW[0]), Image.BILINEAR)
    crop.save(out_path, quality=95)


def main():
    rng = random.Random(RANDOM_SEED)

    # 1. Índice de imagens com CSV e split por sessão
    images = []
    for csv_path in glob.glob(os.path.join(BBOXES_DIR, "*.csv")):
        stem = os.path.splitext(os.path.basename(csv_path))[0]
        img_path = os.path.join(IMAGES_DIR, stem + ".jpg")
        if os.path.isfile(img_path):
            # split_by_session espera tuplas (path, label); o label é irrelevante aqui
            images.append((img_path, csv_path))
    images.sort()
    train, val, test = split_by_session(images)
    split_of = {p: s for s, lst in (("train", train), ("val", val), ("test", test)) for p, _ in lst}

    for split in ("train", "val", "test"):
        for name in CLASS_NAMES:
            os.makedirs(os.path.join(CROPS_DIR, split, name), exist_ok=True)

    # Lados dos recortes de plantas, usados para sortear o tamanho dos recortes de solo
    plant_sides = []
    rows = []
    counts = collections.Counter()

    # 2. Recortes de plantas
    for i, (img_path, csv_path) in enumerate(images):
        if (i + 1) % 200 == 0 or (i + 1) == len(images):
            print(f"[crops] Imagens: {i+1}/{len(images)}", end="\r", flush=True)

        bboxes = _read_bboxes(csv_path)
        split = split_of[img_path]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        img = None

        for j, (l, t, r, b, lid, _, _) in enumerate(bboxes):
            if lid == FALLBACK_LABEL_ID or not (0 <= lid < 9):
                continue
            if img is None:
                img = Image.open(img_path).convert("RGB")
            side = int(max(CROP_CONTEXT * max(r - l, b - t), CROP_MIN_SIDE))
            box = _square_box((l + r) / 2, (t + b) / 2, side, *img.size)
            plant_sides.append(box[3] - box[1])   # altura

            rel = os.path.join(split, CLASS_NAMES[lid], f"{stem}_{j:03d}.jpg")
            _save_crop(img, box, os.path.join(CROPS_DIR, rel))
            rows.append((rel.replace("\\", "/"), int(lid), split))
            counts[(split, int(lid))] += 1

        # 3. Recortes de solo (sem nenhuma bbox, inclusive as de label 255)
        if USE_SOIL_CLASS and plant_sides:
            if img is None:
                img = Image.open(img_path).convert("RGB")
            made = 0
            for _ in range(50):  # tentativas
                if made >= SOIL_PER_IMAGE:
                    break
                side = rng.choice(plant_sides)
                half_w = side * CROP_ASPECT / 2
                cx = rng.uniform(half_w, img.size[0] - half_w)
                cy = rng.uniform(side / 2, img.size[1] - side / 2)
                box = _square_box(cx, cy, side, *img.size)
                if _overlaps_any(box, bboxes):
                    continue
                rel = os.path.join(split, CLASS_NAMES[SOIL_CLASS], f"{stem}_soil{made}.jpg")
                _save_crop(img, box, os.path.join(CROPS_DIR, rel))
                rows.append((rel.replace("\\", "/"), SOIL_CLASS, split))
                counts[(split, SOIL_CLASS)] += 1
                made += 1

    print()

    # 4. Índice
    index_path = os.path.join(CROPS_DIR, "index.csv")
    with open(index_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        w.writerows(rows)

    print(f"[crops] {len(rows)} recortes salvos em {CROPS_DIR}")
    print(f"  {'classe':12s} {'treino':>8s} {'val':>8s} {'teste':>8s}")
    for c in range(NUM_CLASSES):
        print(f"  {CLASS_NAMES[c]:12s} " + " ".join(f"{counts[(s, c)]:8d}" for s in ("train", "val", "test")))
    print(f"[crops] Índice: {index_path}")


if __name__ == "__main__":
    main()
