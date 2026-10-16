"""
train_teacher.py — Treinamento em duas fases do modelo Professor (MobileNetV2 1.0).

Fase 1 – Aquecimento do cabeçalho:
    O backbone permanece congelado. Apenas as camadas densas customizadas
    são treinadas por TEACHER_HEAD_EPOCHS epochs com LR alto.

Fase 2 – Fine-tuning parcial:
    As últimas TEACHER_UNFREEZE_LAYERS do backbone são descongeladas e
    treinadas com LR muito menor por TEACHER_FINETUNE_EPOCHS epochs.

Uso:
    python train_teacher.py            # fases 1 e 2
    python train_teacher.py --resume   # retoma a fase 2 a partir de best.keras

O modelo final é salvo em:
    destilation/checkpoints/teacher/
"""

import os
import sys

# Garante que o diretório pai esteja no path ao rodar como script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")   # backend sem interface gráfica (compatível com servidor)
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

from config import (
    TEACHER_CKPT, TEACHER_HEAD_EPOCHS, TEACHER_FINETUNE_EPOCHS,
    TEACHER_HEAD_LR, TEACHER_FINETUNE_LR, TEACHER_UNFREEZE_LAYERS,
    PATIENCE_EARLY_STOP,
)
from dataset import build_datasets
from models  import build_teacher, unfreeze_teacher_top, count_params, MacroF1Callback


# ──────────────────────────────────────────────────────────────
# Callbacks
# ──────────────────────────────────────────────────────────────

def make_callbacks(ckpt_dir: str, val_ds, monitor: str = "val_f1_macro") -> list:
    os.makedirs(ckpt_dir, exist_ok=True)
    return [
        MacroF1Callback(val_ds),   # precisa vir antes dos callbacks que monitoram val_f1_macro
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "best.keras"),
            monitor=monitor,
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode="max",
            patience=PATIENCE_EARLY_STOP,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(ckpt_dir, "logs"),
            histogram_freq=0,
        ),
    ]


# ──────────────────────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────────────────────

def plot_history(histories: list, save_path: str) -> None:
    """Plota loss e accuracy de uma ou mais fases de treinamento."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    offset = 0

    for hist in histories:
        epochs = range(offset, offset + len(hist.epoch))
        axes[0].plot(epochs, hist.history["loss"],     label=f"treino (fase {histories.index(hist)+1})")
        axes[0].plot(epochs, hist.history["val_loss"], label=f"val   (fase {histories.index(hist)+1})", linestyle="--")
        axes[1].plot(epochs, hist.history["accuracy"],     label=f"treino (fase {histories.index(hist)+1})")
        axes[1].plot(epochs, hist.history["val_accuracy"], label=f"val   (fase {histories.index(hist)+1})", linestyle="--")
        axes[2].plot(epochs, hist.history["val_f1_macro"], label=f"F1 macro val (fase {histories.index(hist)+1})")
        axes[2].plot(epochs, hist.history["val_bal_acc"],  label=f"acc. balanceada val (fase {histories.index(hist)+1})", linestyle="--")
        offset += len(hist.epoch)

    axes[0].set_title("Loss — Professor"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].set_title("Accuracy — Professor"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    axes[2].set_title("Métricas balanceadas — Professor"); axes[2].set_xlabel("Epoch"); axes[2].legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[teacher] Curvas salvas em: {save_path}")
    plt.close()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main(resume: bool = False):
    print("=" * 60)
    print("  Treinamento do Professor — MobileNetV2")
    print("=" * 60)

    # ── 1. Dados ──────────────────────────────────────────────
    train_ds, val_ds, _, _ = build_datasets()

    # Balanceamento vem da amostragem suavizada do dataset; CE padrão.
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    histories = []

    if resume:
        # ── Retomar: pula a fase 1 e continua o fine-tuning do best.keras ──
        best_path = os.path.join(TEACHER_CKPT, "best.keras")
        teacher = keras.models.load_model(best_path, compile=False)
        print(f"[teacher] Retomando a partir de: {best_path}")
    else:
        # ── 2. Modelo ─────────────────────────────────────────
        teacher = build_teacher()
        print(f"[teacher] Parametros totais: {count_params(teacher):,}")
        teacher.summary(line_length=90)

        # ── 3. Fase 1 — Cabeçalho ─────────────────────────────
        print("\n[FASE 1] Treinando cabecalho (backbone congelado) ...")
        teacher.compile(
            optimizer=keras.optimizers.Adam(learning_rate=TEACHER_HEAD_LR),
            loss=loss_fn,
            metrics=["accuracy"],
        )
        histories.append(teacher.fit(
            train_ds,
            validation_data=val_ds,
            epochs=TEACHER_HEAD_EPOCHS,
            callbacks=make_callbacks(TEACHER_CKPT, val_ds),
            verbose=1,
        ))

    # ── 4. Fase 2 — Fine-tuning ───────────────────────────────
    print(f"\n[FASE 2] Fine-tuning das ultimas {TEACHER_UNFREEZE_LAYERS} camadas ...")
    unfreeze_teacher_top(teacher, n_layers=TEACHER_UNFREEZE_LAYERS)
    teacher.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TEACHER_FINETUNE_LR),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    histories.append(teacher.fit(
        train_ds,
        validation_data=val_ds,
        # ao retomar, a 1a época de fine-tuning já foi feita
        epochs=TEACHER_FINETUNE_EPOCHS - (1 if resume else 0),
        callbacks=make_callbacks(TEACHER_CKPT, val_ds),
        verbose=1,
    ))

    # ── 5. Salvar modelo final ────────────────────────────────
    final_path = os.path.join(TEACHER_CKPT, "teacher_final.keras")
    teacher.save(final_path)
    print(f"\n[teacher] Modelo final salvo em: {final_path}")

    # ── 6. Plot ───────────────────────────────────────────────
    plot_path = os.path.join(TEACHER_CKPT, "teacher_training_curves.png")
    plot_history(histories, save_path=plot_path)

    # ── 7. Avaliacao rapida no val set ────────────────────────
    val_loss, val_acc = teacher.evaluate(val_ds, verbose=0)
    print(f"\n[teacher] Val loss: {val_loss:.4f} | Val accuracy: {val_acc:.4f}")


if __name__ == "__main__":
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=3500)]
        )
        print(f"[info] GPU: {gpus[0].name}")
    else:
        # TF ja usa todos os nucleos automaticamente.
        # Para forcar, defina TF_NUM_INTRAOP_THREADS=4 no ambiente antes de iniciar.
        n_threads = tf.config.threading.get_intra_op_parallelism_threads()
        print(f"[info] CPU mode — {n_threads or 'auto'} threads (i5-7500).")
        print("[info] Treino em CPU: cada época leva alguns minutos (96x96).")

    main(resume="--resume" in sys.argv)
