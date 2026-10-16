"""
models.py — Teacher (MobileNetV2 alpha=1.0) e Aluno (MobileNetV2 alpha=0.35)
com a classe DistillationModel para destilação de conhecimento.

Entrada dos modelos: RGB float 0-255. A camada Rescaling interna converte
para [-1, 1], que é o que os pesos ImageNet do MobileNetV2 esperam. Assim o
TFLite int8 recebe uint8 0-255 direto da câmera da ESP32-CAM.

Loss de destilação:
    L = alpha * T^2 * KL(softmax(z_t/T) || softmax(z_s/T))
      + (1 - alpha) * CE(y_true, softmax(z_s))
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import f1_score, balanced_accuracy_score

from config import NUM_CLASSES, IMG_SIZE, TEMPERATURE, ALPHA, STUDENT_ALPHA


def _preprocess(name: str) -> layers.Layer:
    """[0, 255] -> [-1, 1] (equivalente a mobilenet_v2.preprocess_input)."""
    return layers.Rescaling(1.0 / 127.5, offset=-1.0, name=name)


# ──────────────────────────────────────────────────────────────
# Professor: MobileNetV2 (alpha=1.0)
# ──────────────────────────────────────────────────────────────

def build_teacher(
    num_classes: int = NUM_CLASSES,
    input_shape: tuple = (*IMG_SIZE, 3),
) -> keras.Model:
    """Professor baseado em MobileNetV2 pré-treinado no ImageNet (backbone começa congelado)."""
    base = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        alpha=1.0,
    )
    base.trainable = False

    inputs = keras.Input(shape=input_shape, name="teacher_input")
    x = _preprocess("teacher_preprocess")(inputs)
    # training=False: BatchNorms do backbone ficam sempre em modo inferência,
    # mesmo quando descongelados no fine-tuning (estabilidade).
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, name="head_dense")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Activation("relu", name="head_relu")(x)
    x = layers.Dropout(0.4, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, name="logits")(x)

    return keras.Model(inputs, outputs, name="Teacher_MobileNetV2")


def unfreeze_teacher_top(model: keras.Model, n_layers: int = 100) -> None:
    """Descongela as últimas `n_layers` camadas do backbone (BatchNorms continuam congeladas)."""
    backbone = next((l for l in model.layers if isinstance(l, keras.Model)), None)
    if backbone is None:
        raise ValueError("Backbone MobileNetV2 nao encontrado no modelo teacher.")

    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    trainable_count = sum(1 for l in backbone.layers if l.trainable)
    print(f"[teacher] Backbone: {backbone.name} | {trainable_count} camadas treinaveis.")


# ──────────────────────────────────────────────────────────────
# Aluno: MobileNetV2 (alpha=0.35) — vai para a ESP32-CAM
# ──────────────────────────────────────────────────────────────

def build_student(
    num_classes: int  = NUM_CLASSES,
    input_shape: tuple = (*IMG_SIZE, 3),
    alpha: float      = STUDENT_ALPHA,
) -> keras.Model:
    """
    MobileNetV2 alpha=0.35 com backbone inteiro treinável.
    Cabeça mínima (GAP -> Dense) para economizar flash na ESP32-CAM:
    a camada densa intermediária antiga (1280x128) custava 164k parâmetros.
    """
    base = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        alpha=alpha,
    )
    base.trainable = True

    inputs = keras.Input(shape=input_shape, name="student_input")
    x = _preprocess("student_preprocess")(inputs)
    # training=False: BatchNorms em modo inferência mesmo treinando os pesos.
    # O BN do MobileNetV2 no Keras usa momentum 0.999 — as médias móveis não
    # acompanham pesos que mudam rápido e a validação degrada a cada época.
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.2, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, name="logits")(x)

    return keras.Model(inputs, outputs, name=f"Student_MobileNetV2_{alpha}")


# ──────────────────────────────────────────────────────────────
# Métricas balanceadas na validação
# ──────────────────────────────────────────────────────────────

class MacroF1Callback(keras.callbacks.Callback):
    """
    Calcula F1 macro e accuracy balanceada no conjunto de validação ao fim de
    cada época e grava em logs["val_f1_macro"] / logs["val_bal_acc"].
    Deve vir ANTES de callbacks que monitoram essas métricas.
    """

    def __init__(self, val_ds: tf.data.Dataset):
        super().__init__()
        self.val_ds = val_ds

    def on_epoch_end(self, epoch, logs=None):
        y_true, y_pred = [], []
        for x, y in self.val_ds:
            y_pred.append(np.argmax(self.model(x, training=False), axis=-1))
            y_true.append(y.numpy())
        y_true = np.concatenate(y_true)
        y_pred = np.concatenate(y_pred)
        f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
        bal = balanced_accuracy_score(y_true, y_pred)
        if logs is not None:
            logs["val_f1_macro"] = f1
            logs["val_bal_acc"]  = bal
        print(f" — val_f1_macro: {f1:.4f} — val_bal_acc: {bal:.4f}")


# ──────────────────────────────────────────────────────────────
# Modelo de Destilação
# ──────────────────────────────────────────────────────────────

class DistillationModel(keras.Model):
    """
    Wrapper Keras que encapsula Professor (congelado) + Aluno e implementa
    a loss de destilação de conhecimento em train_step / test_step.
    """

    def __init__(
        self,
        teacher: keras.Model,
        student: keras.Model,
        temperature: float = TEMPERATURE,
        alpha: float       = ALPHA,
    ):
        super().__init__()
        self.teacher     = teacher
        self.student     = student
        self.temperature = temperature
        self.alpha       = alpha

        self._ce_loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self._kl_loss = keras.losses.KLDivergence()

        self._loss_tracker    = keras.metrics.Mean(name="loss")
        self._distill_tracker = keras.metrics.Mean(name="distill_loss")
        self._student_tracker = keras.metrics.Mean(name="student_loss")
        self._acc_tracker     = keras.metrics.SparseCategoricalAccuracy(name="accuracy")

    @property
    def metrics(self):
        return [
            self._loss_tracker,
            self._distill_tracker,
            self._student_tracker,
            self._acc_tracker,
        ]

    def call(self, inputs, training=False):
        return self.student(inputs, training=training)

    def _compute_losses(self, x, y, training: bool):
        teacher_logits = self.teacher(x, training=False)
        student_logits = self.student(x, training=training)

        soft_teacher = tf.nn.softmax(teacher_logits / self.temperature)
        soft_student = tf.nn.softmax(student_logits / self.temperature)
        distill_loss = self._kl_loss(soft_teacher, soft_student) * self.temperature ** 2
        student_loss = self._ce_loss(y, student_logits)
        total_loss   = self.alpha * distill_loss + (1.0 - self.alpha) * student_loss
        return total_loss, distill_loss, student_loss, student_logits

    def _update_metrics(self, y, total_loss, distill_loss, student_loss, student_logits):
        self._loss_tracker.update_state(total_loss)
        self._distill_tracker.update_state(distill_loss)
        self._student_tracker.update_state(student_loss)
        self._acc_tracker.update_state(y, student_logits)
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        x, y = data[:2]
        with tf.GradientTape() as tape:
            total_loss, distill_loss, student_loss, student_logits = self._compute_losses(x, y, training=True)
        grads = tape.gradient(total_loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))
        return self._update_metrics(y, total_loss, distill_loss, student_loss, student_logits)

    def test_step(self, data):
        x, y = data[:2]
        losses = self._compute_losses(x, y, training=False)
        return self._update_metrics(y, *losses)


# ──────────────────────────────────────────────────────────────
# Utilitário
# ──────────────────────────────────────────────────────────────

def count_params(model: keras.Model) -> int:
    return model.count_params()


if __name__ == "__main__":
    teacher = build_teacher()
    student = build_student()
    print("Professor (MobileNetV2 1.0) —", count_params(teacher), "parametros")
    print("Aluno     (MobileNetV2 0.35)—", count_params(student), "parametros")
    print(f"Reducao   — {count_params(teacher)/count_params(student):.1f}x")
