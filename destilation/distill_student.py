"""
distill_student.py — Destilação de conhecimento do Professor para o Aluno (MobileNetV2).

O Professor treinado é carregado frozen. O Aluno é treinado usando a loss de
destilação combinada (KL sobre soft labels + CE sobre hard labels).

Uso:
    python distill_student.py           # com destilação (requer train_teacher.py antes)
    python distill_student.py --no-kd   # ablação: mesmo aluno, só com os rótulos (CE)
    python distill_student.py --no-kd --resume   # continua um treino interrompido

--resume: carrega os melhores pesos salvos e continua da última época concluída,
com o learning rate e os contadores de paciência (EarlyStopping/ReduceLROnPlateau)
de onde pararam. O estado vem de resume_state.json (gravado a cada época) ou,
se não existir, é reconstruído a partir do log do treino. O estado interno do
Adam não é salvo: ele recomeça zerado.

O modelo Aluno final é salvo em:
    destilation/checkpoints_v2/student/        (com destilação)
    destilation/checkpoints_v2/student_nokd/   (ablação, + test_summary.txt)
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, f1_score,
)

from config import (
    CHECKPOINTS, TEACHER_CKPT, STUDENT_CKPT, CLASS_NAMES, NUM_CLASSES,
    STUDENT_EPOCHS, STUDENT_LR,
    TEMPERATURE, ALPHA, PATIENCE_EARLY_STOP,
)
from dataset import build_datasets
from models  import build_student, DistillationModel, count_params, MacroF1Callback


# ──────────────────────────────────────────────────────────────
# Callbacks para o modelo de destilação
# ──────────────────────────────────────────────────────────────

def make_callbacks(ckpt_dir: str, val_ds, resume_state: dict | None = None) -> list:
    os.makedirs(ckpt_dir, exist_ok=True)

    # Salva apenas os pesos do aluno (não do wrapper DistillationModel)
    student_ckpt_path = os.path.join(ckpt_dir, "student_best_weights.weights.h5")

    class SaveStudentWeights(keras.callbacks.Callback):
        """Salva os pesos do aluno quando o F1 macro de validação melhora."""
        def __init__(self, path, best=0.0):
            super().__init__()
            self.path    = path
            self.best    = best

        def on_epoch_end(self, epoch, logs=None):
            val_f1 = logs.get("val_f1_macro", 0.0)
            if val_f1 > self.best:
                self.best = val_f1
                # wrapper de destilação -> .student; ablação sem KD -> o próprio modelo
                getattr(self.model, "student", self.model).save_weights(self.path)
                print(f"[student] Melhores pesos salvos (val_f1_macro={val_f1:.4f})")

    rs = resume_state or {}
    save_cb = SaveStudentWeights(student_ckpt_path, best=rs.get("best_f1", 0.0))
    early = keras.callbacks.EarlyStopping(
        monitor="val_f1_macro",
        patience=PATIENCE_EARLY_STOP,
        mode="max",
        restore_best_weights=False,
        verbose=1,
    )
    plateau = keras.callbacks.ReduceLROnPlateau(
        monitor="val_f1_macro",
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1,
    )

    class TrainState(keras.callbacks.Callback):
        """No início: restaura best/wait dos callbacks (se --resume).
        Ao fim de cada época: grava resume_state.json para um --resume futuro."""
        def __init__(self, best_epoch):
            super().__init__()
            self.best_epoch = best_epoch

        def on_train_begin(self, logs=None):   # roda depois do reset dos outros
            if resume_state:
                early.best = plateau.best = resume_state["best_f1"]
                early.wait = resume_state["es_wait"]
                plateau.wait = resume_state["rlr_wait"]

        def on_epoch_end(self, epoch, logs=None):
            if save_cb.best == logs.get("val_f1_macro"):
                self.best_epoch = epoch + 1
            state = {
                "epochs_done": epoch + 1,
                "best_epoch": self.best_epoch,
                "best_f1": float(save_cb.best),
                "lr": float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)),
                "es_wait": int(early.wait),
                "rlr_wait": int(plateau.wait),
            }
            with open(os.path.join(ckpt_dir, "resume_state.json"), "w") as f:
                json.dump(state, f, indent=2)

    return [
        MacroF1Callback(val_ds),   # precisa vir antes dos callbacks que monitoram val_f1_macro
        save_cb,
        early,
        plateau,
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(ckpt_dir, "logs"),
        ),
        TrainState(rs.get("best_epoch", 0)),   # por último: lê o estado já atualizado
    ]


def state_from_log(log_path: str) -> dict:
    """Reconstrói o estado do treino a partir do log (para runs sem resume_state.json)."""
    text = open(log_path, encoding="utf-8", errors="ignore").read()
    marks = list(re.finditer(r"Epoch (\d+)/\d+", text))
    f1s = []   # F1 de validação das épocas concluídas, em ordem
    for i, m in enumerate(marks):
        seg = text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        hit = re.search(r"val_f1_macro: ([0-9.]+)", seg)
        if hit is None:
            break   # época interrompida no meio
        f1s.append(float(hit.group(1)))
    if not f1s:
        raise RuntimeError(f"Nenhuma época concluída encontrada em {log_path}")
    if re.search(r"Epoch \d+: early stopping", text):
        raise RuntimeError("O treino já terminou por early stopping; nada a retomar.")

    best_epoch, best = 0, 0.0
    for ep, v in enumerate(f1s, 1):
        if v > best:          # mesma regra do SaveStudentWeights
            best_epoch, best = ep, v
    done = len(f1s)
    reductions = [(int(e), float(lr)) for e, lr in re.findall(
        r"Epoch (\d+): ReduceLROnPlateau reducing learning rate to ([0-9.eE+-]+?)\.?\s", text)
        if int(e) <= done]
    lr = reductions[-1][1] if reductions else STUDENT_LR
    last_red = reductions[-1][0] if reductions else 0
    return {
        "epochs_done": done,
        "best_epoch": best_epoch,
        "best_f1": best,
        "lr": lr,
        "es_wait": done - best_epoch,
        "rlr_wait": done - max(best_epoch, last_red),
    }


def load_resume_state(ckpt_dir: str, log_path: str) -> dict:
    path = os.path.join(ckpt_dir, "resume_state.json")
    if os.path.exists(path):
        with open(path) as f:
            state, src = json.load(f), path
    else:
        state, src = state_from_log(log_path), log_path
    print(f"[resume] Estado lido de {src}:")
    for k, v in state.items():
        print(f"[resume]   {k:<12}: {v}")
    if state["es_wait"] >= PATIENCE_EARLY_STOP:
        raise RuntimeError("Paciência do EarlyStopping já esgotada; nada a retomar.")
    return state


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

def evaluate_on_test(student: keras.Model, test_ds, out_path: str) -> None:
    """Métricas no conjunto de teste (mesmas do evaluate.py) e resumo em texto."""
    y_true, y_pred = [], []
    for x, y in test_ds:
        y_pred.append(np.argmax(student(x, training=False), axis=-1))
        y_true.append(y.numpy())
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                                   target_names=CLASS_NAMES, zero_division=0, digits=3)
    text = (f"Aluno SEM destilacao (ablação) — conjunto de TESTE\n"
            f"  Accuracy        : {acc:.4f}\n  Acc. balanceada : {bal:.4f}\n"
            f"  F1 macro        : {f1m:.4f}\n\n{report}")
    print("\n" + text)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[student] Resumo do teste salvo em: {out_path}")


def main(no_kd: bool = False, resume: bool = False):
    ckpt_dir = STUDENT_CKPT + "_nokd" if no_kd else STUDENT_CKPT
    resume_state = None
    if resume:
        log_path = os.path.join(CHECKPOINTS, "student_nokd.log" if no_kd else "pipeline.log")
        resume_state = load_resume_state(ckpt_dir, log_path)
    print("=" * 60)
    if no_kd:
        print("  ABLAÇÃO — Aluno MobileNetV2 SEM destilação (só cross-entropy)")
    else:
        print("  Destilação de Conhecimento — MobileNetV2 (Aluno)")
        print(f"  Temperatura : {TEMPERATURE}")
        print(f"  Alpha       : {ALPHA}  (destilação) / {1-ALPHA:.1f} (supervisão)")
    print("=" * 60)

    # ── 1. Dados ──────────────────────────────────────────────
    train_ds, val_ds, test_ds, _ = build_datasets()

    # ── 2. Construir Aluno ────────────────────────────────────
    student = build_student()
    print(f"[student] Parâmetros: {count_params(student):,}")

    lr = STUDENT_LR
    initial_epoch = 0
    if resume_state:
        student.load_weights(os.path.join(ckpt_dir, "student_best_weights.weights.h5"))
        lr = resume_state["lr"]
        initial_epoch = resume_state["epochs_done"]
        print(f"[resume] Pesos da época {resume_state['best_epoch']} carregados; "
              f"continuando na época {initial_epoch + 1} com LR {lr:g}")

    if no_kd:
        # Mesmo aluno, otimizador, LR, dados e callbacks — só sem o professor
        train_model = student
        train_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
    else:
        # ── 3. Carregar Professor ─────────────────────────────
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
        print(f"[info]    Compressão: {count_params(teacher)/count_params(student):.1f}×")

        # ── 4. Modelo de Destilação ───────────────────────────
        train_model = DistillationModel(
            teacher=teacher,
            student=student,
            temperature=TEMPERATURE,
            alpha=ALPHA,
        )
        train_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            # loss gerenciada internamente pelo DistillationModel
        )

    # ── 5. Treinamento ────────────────────────────────────────
    print(f"\n[student] Iniciando treino por até {STUDENT_EPOCHS} epochs …")
    history = train_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STUDENT_EPOCHS,
        initial_epoch=initial_epoch,
        callbacks=make_callbacks(ckpt_dir, val_ds, resume_state),
        verbose=1,
    )

    # ── 6. Salvar modelo aluno final ──────────────────────────
    # Carregar melhores pesos salvos pelo callback
    best_weights_path = os.path.join(ckpt_dir, "student_best_weights.weights.h5")
    if os.path.exists(best_weights_path):
        student.load_weights(best_weights_path)
        print(f"[student] Melhores pesos carregados de: {best_weights_path}")

    final_student_path = os.path.join(ckpt_dir, "student_final.keras")
    student.save(final_student_path)
    print(f"[student] Modelo final salvo em: {final_student_path}")

    # ── 7. Plot ───────────────────────────────────────────────
    plot_path = os.path.join(ckpt_dir, "distillation_curves.png")
    plot_distillation_curves(history, save_path=plot_path)

    if no_kd:
        evaluate_on_test(student, test_ds, os.path.join(ckpt_dir, "test_summary.txt"))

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
    main(no_kd="--no-kd" in sys.argv, resume="--resume" in sys.argv)
