"""
evaluate.py — Avaliação comparativa Professor vs Aluno no conjunto de teste.

Métricas calculadas para cada modelo:
    - Accuracy (top-1)
    - F1-score macro e por classe
    - Classification Report completo
    - Confusion Matrix (normalizada)
    - Número de parâmetros e tamanho estimado

Uso:
    python evaluate.py

Requer que train_teacher.py e distill_student.py tenham sido executados.

Saídas salvas em:
    destilation/checkpoints/evaluation/
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
)

from config import (
    TEACHER_CKPT, STUDENT_CKPT, EVAL_DIR, CLASS_NAMES, NUM_CLASSES, DATASET_VARIANT,
)
from dataset import build_datasets
from models  import count_params


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def get_predictions(model: keras.Model, dataset: tf.data.Dataset):
    """Retorna (y_true, y_pred) usando argmax sobre logits."""
    all_true, all_pred = [], []
    for imgs, labels in dataset:
        logits = model(imgs, training=False)
        preds  = tf.argmax(logits, axis=-1).numpy()
        all_true.extend(labels.numpy())
        all_pred.extend(preds)
    return np.array(all_true), np.array(all_pred)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    title: str,
    save_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(ticks); ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    ax.set_title(title)
    ax.set_ylabel("Label Real")
    ax.set_xlabel("Label Predito")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[eval] Confusion matrix salva em: {save_path}")
    plt.close()


def print_report(model_name: str, y_true, y_pred) -> dict:
    acc    = accuracy_score(y_true, y_pred)
    f1_mac = f1_score(y_true, y_pred, average="macro",  zero_division=0)
    f1_w   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    bal    = balanced_accuracy_score(y_true, y_pred)

    print(f"\n{'─'*55}")
    print(f"  {model_name}")
    print(f"{'─'*55}")
    print(f"  Accuracy          : {acc:.4f}")
    print(f"  F1 (macro)        : {f1_mac:.4f}")
    print(f"  F1 (weighted)     : {f1_w:.4f}")
    print(f"  Acc. balanceada   : {bal:.4f}")
    report = classification_report(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                                   target_names=CLASS_NAMES, zero_division=0, digits=3)
    print()
    print(report)

    return {"accuracy": acc, "f1_macro": f1_mac, "f1_weighted": f1_w, "bal_acc": bal, "report": report}


def compare_bar_chart(results: dict, save_path: str) -> None:
    """Gráfico de barras comparando accuracy e F1 entre Professor e Aluno."""
    models   = list(results.keys())
    accs     = [results[m]["accuracy"]   for m in models]
    f1_macros = [results[m]["f1_macro"]  for m in models]
    bals      = [results[m]["bal_acc"]   for m in models]

    x = np.arange(len(models))
    width = 0.27

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width, accs,      width, label="Accuracy",         color="#4C72B0")
    bars2 = ax.bar(x,         bals,      width, label="Acc. balanceada",  color="#55A868")
    bars3 = ax.bar(x + width, f1_macros, width, label="F1 Macro",         color="#DD8452")

    ax.set_ylim(0, 1.1)
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=12)
    ax.set_ylabel("Score"); ax.set_title("Comparação Professor vs Aluno")
    ax.legend()

    for bar in list(bars1) + list(bars2) + list(bars3):
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[eval] Comparação salva em: {save_path}")
    plt.close()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    os.makedirs(EVAL_DIR, exist_ok=True)

    print("=" * 60)
    print("  Avaliação — Professor vs Aluno (conjunto de TESTE)")
    print("=" * 60)

    # ── 1. Dados ──────────────────────────────────────────────
    _, _, test_ds, _ = build_datasets()

    # ── 2. Carregar modelos ───────────────────────────────────
    teacher_path = os.path.join(TEACHER_CKPT, "teacher_final.keras")
    student_path = os.path.join(STUDENT_CKPT,  "student_final.keras")

    if not os.path.exists(teacher_path):
        raise FileNotFoundError(f"Professor não encontrado: {teacher_path}")
    if not os.path.exists(student_path):
        raise FileNotFoundError(f"Aluno não encontrado: {student_path}")

    teacher = keras.models.load_model(teacher_path, compile=False)
    student = keras.models.load_model(student_path, compile=False)

    # ── 3. Estatísticas de modelos ────────────────────────────
    t_params = count_params(teacher)
    s_params = count_params(student)
    print(f"\n[info] Professor — {t_params:,} parâmetros  (~{t_params*4/1e6:.1f} MB fp32)")
    print(f"[info] Aluno     — {s_params:,} parâmetros  (~{s_params*4/1e6:.1f} MB fp32)")
    print(f"[info] Compressão: {t_params/s_params:.1f}×\n")

    # ── 4. Predições ──────────────────────────────────────────
    print("[eval] Gerando predições do Professor …")
    y_true, y_pred_teacher = get_predictions(teacher, test_ds)

    print("[eval] Gerando predições do Aluno …")
    _, y_pred_student = get_predictions(student, test_ds)

    # ── 5. Relatórios ─────────────────────────────────────────
    results = {}
    results["teacher"] = print_report(
        "Professor (MobileNetV2)", y_true, y_pred_teacher
    )
    results["student"] = print_report(
        "Aluno (MobileNetV2 — destilado)", y_true, y_pred_student
    )

    # ── 6. Confusion Matrices ─────────────────────────────────
    for model_name, y_pred, fname in [
        ("Professor (MobileNetV2)",        y_pred_teacher, "cm_teacher.png"),
        ("Aluno (MobileNetV2 destilado)",  y_pred_student, "cm_student.png"),
    ]:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)), normalize="true")
        plot_confusion_matrix(
            cm, CLASS_NAMES,
            title=f"Confusion Matrix — {model_name}",
            save_path=os.path.join(EVAL_DIR, fname),
        )

    # ── 7. Gráfico comparativo ────────────────────────────────
    compare_bar_chart(results, save_path=os.path.join(EVAL_DIR, "comparison.png"))

    # ── 8. Salvar resumo em texto ─────────────────────────────
    summary_path = os.path.join(EVAL_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("CropAndWeed — Destilacao de Conhecimento (recortes 96x96)\n")
        f.write(f"Variante: {DATASET_VARIANT} | Classes: {NUM_CLASSES} ({', '.join(CLASS_NAMES)})\n")
        f.write("Conjunto de TESTE: sessoes nunca vistas, distribuicao natural de classes\n\n")
        for key, name, n in (("teacher", "Professor (MobileNetV2 1.0)", t_params),
                             ("student", "Aluno (MobileNetV2 0.35)", s_params)):
            r = results[key]
            f.write(f"{name} — {n:,} params\n")
            f.write(f"  Accuracy        : {r['accuracy']:.4f}\n")
            f.write(f"  Acc. balanceada : {r['bal_acc']:.4f}\n")
            f.write(f"  F1 macro        : {r['f1_macro']:.4f}\n\n")
            f.write(r["report"] + "\n")
        f.write(f"Compressao: {t_params/s_params:.1f}x\n")
    print(f"\n[eval] Resumo salvo em: {summary_path}")
    print("[eval] Avaliacao concluida!")


if __name__ == "__main__":
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    main()
