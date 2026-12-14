"""
bootstrap_ci.py — Intervalos de confiança (IC 95%) das métricas no conjunto de teste.

Bootstrap POR SESSÃO de gravação: em cada reamostragem sorteiam-se sessões
inteiras do teste (com reposição), não recortes isolados. Recortes da mesma
sessão são correlacionados; reamostrar recortes daria ICs estreitos demais.

Também calcula a diferença PAREADA entre modelos (mesmas reamostragens),
p.ex. aluno com destilação − aluno sem destilação.

As previsões de cada modelo ficam em cache em checkpoints_v2/predictions/.

Uso (as variáveis de ambiente escolhem os checkpoints, como em config.py):
    python bootstrap_ci.py                                    # 96x96, divisão original
    set INPUT_VARIANT=80x60 & python bootstrap_ci.py          # 80x60
    set SPLIT_VARIANT=strat & python bootstrap_ci.py          # divisão 70/15/15 por classe
Saída:
    <CHECKPOINTS>/evaluation/bootstrap_ci.txt
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from config import CHECKPOINTS, EVAL_DIR, TFLITE_DIR, TEACHER_CKPT, STUDENT_CKPT, NUM_CLASSES, MODEL_SUFFIX
from dataset import load_crop_index, _load, _resize_eval

N_BOOT  = 2000
SEED    = 0
PRED_DIR = os.path.join(CHECKPOINTS, "predictions")

# nome -> (tipo, caminho); modelos ausentes (p.ex. int8 puro no 80x60) são pulados
MODELS = {
    "teacher":          ("keras",  os.path.join(TEACHER_CKPT, "teacher_final.keras")),
    "student_kd_fp32":  ("keras",  os.path.join(STUDENT_CKPT, "student_final.keras")),
    "student_nokd_fp32": ("keras", os.path.join(STUDENT_CKPT + "_nokd", "student_final.keras")),
    "student_kd_mixed": ("tflite", os.path.join(TFLITE_DIR, f"student_int8{MODEL_SUFFIX}.tflite")),
    "student_kd_int8":  ("tflite", os.path.join(TFLITE_DIR, "student_int8_puro.tflite")),
}
# diferenças pareadas (a − b) a reportar
PAIRS = [
    ("student_kd_fp32", "student_nokd_fp32"),   # efeito da destilação
    ("student_kd_mixed", "student_kd_int8"),    # quantização seletiva vs int8 puro
    ("teacher", "student_kd_fp32"),             # custo da compressão
]


def session_of(path: str) -> str:
    name = os.path.basename(path)            # ave-0035-0002_003.jpg
    a, b = name.split("-")[:2]
    return f"{a}-{b}"


def test_dataset(samples):
    paths = [p for p, _ in samples]
    labels = [c for _, c in samples]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).map(_resize_eval, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(64).prefetch(tf.data.AUTOTUNE)


def predict(kind: str, path: str, ds) -> np.ndarray:
    preds = []
    if kind == "keras":
        model = keras.models.load_model(path, compile=False)
        for x, _ in ds:
            preds.append(np.argmax(model(x, training=False), axis=-1))
        return np.concatenate(preds)

    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    scale, zero = inp["quantization"]
    for x, _ in ds:
        for img in x.numpy():
            if inp["dtype"] == np.uint8:
                img = np.clip(np.round(img / scale + zero), 0, 255).astype(np.uint8)
            else:
                img = img.astype(np.float32)
            it.set_tensor(inp["index"], img[None])
            it.invoke()
            preds.append(int(np.argmax(it.get_tensor(out["index"])[0])))
    return np.array(preds)


def metrics(y, p):
    # F1 macro sobre as classes presentes em y: se uma reamostragem não sorteou
    # nenhuma sessão com uma classe rara, ela não entra como F1 = 0.
    present = np.unique(y)
    return (accuracy_score(y, p),
            balanced_accuracy_score(y, p),
            f1_score(y, p, average="macro", labels=present, zero_division=0))


def main():
    os.makedirs(PRED_DIR, exist_ok=True)
    samples = load_crop_index()["test"]
    y = np.array([c for _, c in samples])
    sessions = np.array([session_of(p) for p, _ in samples])
    ds = test_dataset(samples)

    preds = {}
    for name, (kind, path) in MODELS.items():
        cache = os.path.join(PRED_DIR, f"{name}.npy")
        if os.path.exists(cache):
            preds[name] = np.load(cache)
        elif os.path.exists(path):
            print(f"[pred] {name} ...", flush=True)
            preds[name] = predict(kind, path, ds)
            np.save(cache, preds[name])
        else:
            print(f"[pred] {name}: modelo ausente ({path}) — pulando")
    for name, p in preds.items():
        assert len(p) == len(y), f"{name}: {len(p)} previsões para {len(y)} amostras"

    # índices de cada sessão
    uniq = np.unique(sessions)
    idx_by_session = [np.where(sessions == s)[0] for s in uniq]
    rng = np.random.default_rng(SEED)
    boot_idx = []
    for _ in range(N_BOOT):
        chosen = rng.integers(0, len(uniq), len(uniq))
        boot_idx.append(np.concatenate([idx_by_session[i] for i in chosen]))

    names = list(preds)
    boot = {n: np.array([metrics(y[ix], preds[n][ix]) for ix in boot_idx]) for n in names}
    point = {n: np.array(metrics(y, preds[n])) for n in names}

    lines = [f"IC 95% por bootstrap de SESSÕES ({len(uniq)} sessões, {len(y)} recortes, {N_BOOT} reamostragens)",
             "", f"{'Modelo':<20} {'Accuracy':>22} {'Acc. balanceada':>22} {'F1 macro':>22}"]
    for n in names:
        cells = []
        for k in range(3):
            lo, hi = np.percentile(boot[n][:, k], [2.5, 97.5])
            cells.append(f"{point[n][k]:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append(f"{n:<20} " + " ".join(f"{c:>22}" for c in cells))

    lines += ["", "Diferenças pareadas (a − b), IC 95% e fração de reamostragens com a ≤ b:",
              f"{'a − b':<42} {'Δ Accuracy':>24} {'Δ Acc. balanceada':>24} {'Δ F1 macro':>24}"]
    for a, b in PAIRS:
        if a not in boot or b not in boot:
            continue
        d = boot[a] - boot[b]
        cells = []
        for k in (0, 1, 2):
            lo, hi = np.percentile(d[:, k], [2.5, 97.5])
            frac = np.mean(d[:, k] <= 0)
            cells.append(f"{point[a][k]-point[b][k]:+.3f} [{lo:+.3f},{hi:+.3f}] p={frac:.3f}")
        lines.append(f"{a + ' − ' + b:<42} " + " ".join(f"{c:>24}" for c in cells))

    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(EVAL_DIR, exist_ok=True)
    out = os.path.join(EVAL_DIR, "bootstrap_ci.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n[done] {out}")


if __name__ == "__main__":
    main()
