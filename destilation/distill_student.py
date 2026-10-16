"""
distill_student.py — Destilação de conhecimento do Professor para o Aluno (MobileNetV2).

O Professor treinado é carregado frozen. O Aluno é treinado usando a loss de
destilação combinada (KL sobre soft labels + CE sobre hard labels).

Uso:
    python distill_student.py

Requer que train_teacher.py tenha sido executado antes.

O modelo Aluno final é salvo em:
    destilation/checkpoints/student/
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

from config import (
    TEACHER_CKPT, STUDENT_CKPT,
    STUDENT_EPOCHS, STUDENT_LR,
    TEMPERATURE, ALPHA, PATIENCE_EARLY_STOP,
)
from dataset import build_datasets
from models  import build_student, DistillationModel, count_params, MacroF1Callback


# ──────────────────────────────────────────────────────────────
# Callbacks para o modelo de destilação
# ──────────────────────────────────────────────────────────────

def make_callbacks(ckpt_dir: str, val_ds) -> list:
    os.makedirs(ckpt_dir, exist_ok=True)

    # Salva apenas os pesos do aluno (não do wrapper DistillationModel)
    student_ckpt_path = os.path.join(ckpt_dir, "student_best_weights.weights.h5")

    class SaveStudentWeights(keras.callbacks.Callback):
        """Salva os pesos do aluno quando o F1 macro de validação melhora."""
        def __init__(self, path):
            super().__init__()
            self.path    = path
            self.best    = 0.0

        def on_epoch_end(self, epoch, logs=None):
            val_f1 = logs.get("val_f1_macro", 0.0)
            if val_f1 > self.best:
                self.best = val_f1
                self.model.student.save_weights(self.path)
                print(f"[student] Melhores pesos salvos (val_f1_macro={val_f1:.4f})")

    return [
        MacroF1Callback(val_ds),   # precisa vir antes dos callbacks que monitoram val_f1_macro
        SaveStudentWeights(student_ckpt_path),
        keras.callbacks.EarlyStopping(
            monitor="val_f1_macro",
            patience=PATIENCE_EARLY_STOP,
            mode="max",
            restore_best_weights=False,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_f1_macro",
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(ckpt_dir, "logs"),
        ),
    ]


# ──────────────────────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────────────────────

def plot_distillation_curves(history, save_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs = range(1, len(history.epoch) + 1)

    # Loss total
    axes[0].plot(epochs, history.history["loss"],     label="treino")
    axes[0].plot(epochs, history.history["val_loss"], label="val", linestyle="--")
    axes[0].set_title("Loss Total (Destilação + CE)")
    axes[0].set_xlabel("Epoch"); axes[0].legend()

    # Loss de destilação vs estudante
    if "distill_loss" in history.history:
        axes[1].plot(epochs, history.history["distill_loss"],     label="destilação (treino)")
        axes[1].plot(epochs, history.history["val_distill_loss"], label="destilação (val)", linestyle="--")
        axes[1].plot(epochs, history.history["student_loss"],     label="CE (treino)")
        axes[1].plot(epochs, history.history["val_student_loss"], label="CE (val)", linestyle="--")
        axes[1].set_title("Decomposição da Loss")
        axes[1].set_xlabel("Epoch"); axes[1].legend()

    # Accuracy
    axes[2].plot(epochs, history.history["accuracy"],     label="treino")
    axes[2].plot(epochs, history.history["val_accuracy"], label="val", linestyle="--")
    axes[2].plot(epochs, history.history["val_f1_macro"], label="F1 macro val")
    axes[2].plot(epochs, history.history["val_bal_acc"],  label="acc. balanceada val", linestyle=":")
    axes[2].set_title("Accuracy / F1 — Aluno")
    axes[2].set_xlabel("Epoch"); axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[student] Curvas salvas em: {save_path}")
    plt.close()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Destilação de Conhecimento — MobileNetV2 (Aluno)")
    print("=" * 60)
    print(f"  Temperatura : {TEMPERATURE}")
    print(f"  Alpha       : {ALPHA}  (destilação) / {1-ALPHA:.1f} (supervisão)")

    # ── 1. Dados ──────────────────────────────────────────────
    train_ds, val_ds, _, _ = build_datasets()

    # ── 2. Carregar Professor ─────────────────────────────────
    teacher_path = os.path.join(TEACHER_CKPT, "teacher_final.keras")
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(
            f"Modelo do professor não encontrado em: {teacher_path}\n"
            "Execute train_teacher.py primeiro."
        )

    teacher = keras.models.load_model(teacher_path, compile=False)
    teacher.trainable = False   # professor sempre congelado
    print(f"[teacher] Carregado: {teacher_path}")
    print(f"[teacher] Parâmetros: {count_params(teacher):,}")

    # ── 3. Construir Aluno ────────────────────────────────────
    student = build_student()
    print(f"[student] Parâmetros: {count_params(student):,}")
    print(f"[info]    Compressão: {count_params(teacher)/count_params(student):.1f}×")

    # ── 4. Modelo de Destilação ───────────────────────────────
    distill_model = DistillationModel(
        teacher=teacher,
        student=student,
        temperature=TEMPERATURE,
        alpha=ALPHA,
    )

    distill_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=STUDENT_LR),
        # loss gerenciada internamente pelo DistillationModel
    )

    # ── 5. Treinamento ────────────────────────────────────────
    print(f"\n[student] Iniciando destilação por até {STUDENT_EPOCHS} epochs …")
    history = distill_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STUDENT_EPOCHS,
        callbacks=make_callbacks(STUDENT_CKPT, val_ds),
        verbose=1,
    )

    # ── 6. Salvar modelo aluno final ──────────────────────────
    # Carregar melhores pesos salvos pelo callback
    best_weights_path = os.path.join(STUDENT_CKPT, "student_best_weights.weights.h5")
    if os.path.exists(best_weights_path):
        student.load_weights(best_weights_path)
        print(f"[student] Melhores pesos carregados de: {best_weights_path}")

    final_student_path = os.path.join(STUDENT_CKPT, "student_final.keras")
    student.save(final_student_path)
    print(f"[student] Modelo final salvo em: {final_student_path}")

    # ── 7. Plot ───────────────────────────────────────────────
    plot_path = os.path.join(STUDENT_CKPT, "distillation_curves.png")
    plot_distillation_curves(history, save_path=plot_path)

    # ── 8. Avaliação rápida no val set ────────────────────────
    # Avalia o aluno standalone (sem o wrapper de destilação)
    student.compile(
        optimizer="adam",
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    val_loss, val_acc = student.evaluate(val_ds, verbose=0)
    print(f"\n[student] Val loss: {val_loss:.4f} | Val accuracy: {val_acc:.4f}")


if __name__ == "__main__":
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[info] GPU: {gpus[0].name}")
    else:
        n_threads = tf.config.threading.get_intra_op_parallelism_threads()
        print(f"[info] CPU mode — {n_threads or 'auto'} threads.")
        print("[info] Treino em CPU: cada época leva alguns minutos (96x96).")
    main()
