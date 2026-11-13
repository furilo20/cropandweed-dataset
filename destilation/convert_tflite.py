"""
convert_tflite.py — Converte o modelo Student (MobileNetV2 0.35) para TFLite
em dois formatos:
  1. fp32  — referência, sem perda de accuracy
  2. int8  — quantizado pós-treino, pronto para microcontroladores

Saídas geradas em destilation/checkpoints_v2/tflite/:
  student_fp32.tflite         ← modelo float32
  student_int8.tflite         ← modelo int8 (menor, mais rápido em MCU)
  student_model_data.cpp      ← array C para TF Lite for Microcontrollers
  student_model_data.h        ← header correspondente
  tflite_report.txt           ← tamanhos e accuracy estimada
"""

import os
import sys
import struct
import shutil
import io
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tensorflow as tf
from tensorflow import keras
from tensorflow.lite.python.util import modify_model_io_type

import random

from sklearn.metrics import f1_score, classification_report

from config import (
    STUDENT_CKPT, TFLITE_DIR, FIRMWARE_DIR, NUM_CLASSES, CLASS_NAMES, IMG_SIZE, RANDOM_SEED,
    MODEL_SUFFIX,
)
from dataset import build_datasets, load_crop_index, _load, _resize_eval

# ──────────────────────────────────────────────
# Configurações
# ──────────────────────────────────────────────

STUDENT_PATH      = os.path.join(STUDENT_CKPT, "student_final.keras")
# Calibração int8 BALANCEADA por classe, tirada do treino (sem augmentation).
# Com a distribuição natural (~70% Weed) as faixas de ativação ficam ajustadas
# para Weed e as classes raras perdem precisão na quantização.
N_CALIB_PER_CLASS = 60

# Camadas mantidas em float32 no modelo "int8". O QuantizationDebugger mostrou
# que quase toda a perda da quantização vem do primeiro bloco do MobileNetV2
# 0.35 (pesos do depthwise inicial): int8 puro F1 macro 0.64 -> com este bloco
# em float 0.72 (= fp32), mesmo tamanho. Lista vazia = int8 puro.
FLOAT_LAYERS = ["Conv1", "expanded_conv"]

# Variante gerada. "--int8-puro" na linha de comando gera um modelo 100% int8
# (FLOAT_LAYERS vazio) com nomes próprios, sem sobrescrever o modelo padrão:
#   student_int8_puro.tflite / tflite_report_puro.txt / student_model_data_int8.cpp/.h
VARIANT_SUFFIX = MODEL_SUFFIX                        # "" no 96x96, "_80x60" na variante
C_VAR_NAME     = "student_model_data" + MODEL_SUFFIX


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def bytes_to_human(n: int) -> str:
    for unit in ["B", "KB", "MB"]:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.2f} MB"


def evaluate_tflite(tflite_path: str, test_ds):
    """Avalia (accuracy, F1 macro) do modelo TFLite no conjunto de teste (imagens 0-255)."""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    inp_det  = interpreter.get_input_details()[0]
    out_det  = interpreter.get_output_details()[0]
    inp_idx  = inp_det["index"]
    out_idx  = out_det["index"]
    inp_type = inp_det["dtype"]
    inp_scale, inp_zero = inp_det["quantization"]

    y_true, y_pred = [], []
    for batch_x, batch_y in test_ds:
        for x, y_true_i in zip(batch_x.numpy(), batch_y.numpy()):
            # Adapta tipo de entrada
            if inp_type == np.uint8:
                x_in = np.clip(
                    np.round(x / inp_scale + inp_zero), 0, 255
                ).astype(np.uint8)
            elif inp_type == np.int8:
                x_in = np.clip(
                    np.round(x / inp_scale + inp_zero), -128, 127
                ).astype(np.int8)
            else:
                x_in = x.astype(np.float32)

            interpreter.set_tensor(inp_idx, x_in[np.newaxis])
            interpreter.invoke()
            out = interpreter.get_tensor(out_idx)[0]
            y_pred.append(int(np.argmax(out)))
            y_true.append(int(y_true_i))
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    acc = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    print()
    print(classification_report(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                                target_names=CLASS_NAMES, zero_division=0, digits=3))
    return acc, f1_score(y_true, y_pred, average="macro", zero_division=0)


def balanced_calibration_set(n_per_class: int = N_CALIB_PER_CLASS) -> list:
    """n_per_class recortes de treino por classe, redimensionados como na inferência."""
    rng = random.Random(RANDOM_SEED)
    by_class = {}
    for path, label in load_crop_index()["train"]:
        by_class.setdefault(label, []).append(path)

    images = []
    for c in sorted(by_class):
        paths = rng.sample(by_class[c], min(n_per_class, len(by_class[c])))
        for p in paths:
            img, _ = _resize_eval(*_load(p, c))
            images.append(img.numpy())
    rng.shuffle(images)
    return images


def generate_c_array(tflite_path: str, out_dir: str, var_name: str = "student_model_data"):
    """
    Gera .cpp e .h para o TF Lite for Microcontrollers (Arduino compila .cpp, não .cc).
    O header traz também o tamanho da entrada e os nomes das classes, para o
    firmware ficar sempre sincronizado com o modelo.
    """
    with open(tflite_path, "rb") as f:
        data = f.read()

    size = len(data)
    hex_lines = []
    for i in range(0, size, 12):
        chunk = data[i:i+12]
        hex_lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk))

    cc_path = os.path.join(out_dir, f"{var_name}.cpp")
    h_path  = os.path.join(out_dir, f"{var_name}.h")

    with open(cc_path, "w") as f:
        f.write(f'#include "{var_name}.h"\n\n')
        f.write("// Gerado automaticamente por convert_tflite.py\n")
        f.write(f"// Modelo: MobileNetV2 alpha=0.35, int8, {IMG_SIZE[0]}x{IMG_SIZE[1]}, entrada RGB uint8 0-255\n")
        f.write(f"// Tamanho: {bytes_to_human(size)}\n\n")
        f.write(f"alignas(16) const unsigned char {var_name}[] = {{\n")
        f.write(",\n".join(hex_lines))
        f.write("\n};\n\n")
        f.write(f"const unsigned int {var_name}_len = {size};\n")

    with open(h_path, "w") as f:
        guard = var_name.upper() + "_H_"
        names = ", ".join(f'"{n}"' for n in CLASS_NAMES)
        f.write(f"#ifndef {guard}\n#define {guard}\n\n")
        f.write("// TF Lite for Microcontrollers - gerado por convert_tflite.py, nao editar\n")
        f.write(f"// Entrada: {IMG_SIZE[0]}x{IMG_SIZE[1]}x3 uint8 RGB 0-255 | Saida: {NUM_CLASSES} logits uint8\n\n")
        f.write(f"extern const unsigned char {var_name}[];\n")
        f.write(f"extern const unsigned int  {var_name}_len;\n\n")
        f.write(f"constexpr int kModelInputWidth  = {IMG_SIZE[1]};\n")
        f.write(f"constexpr int kModelInputHeight = {IMG_SIZE[0]};\n")
        f.write(f"constexpr int kModelNumClasses  = {NUM_CLASSES};\n")
        f.write(f"static const char* const kModelClassNames[kModelNumClasses] = {{{names}}};\n\n")
        f.write(f"#endif  // {guard}\n")

    return cc_path, h_path


def copy_to_firmware(paths) -> None:
    """Copia o modelo para o projeto PlatformIO (.cpp -> src/, .h -> include/), se ele existir."""
    if not os.path.isfile(os.path.join(FIRMWARE_DIR, "platformio.ini")):
        return
    for p in paths:
        sub = "include" if p.endswith(".h") else "src"
        shutil.copy2(p, os.path.join(FIRMWARE_DIR, sub))
    print(f"[cc]   Copiado para o firmware: {FIRMWARE_DIR}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    os.makedirs(TFLITE_DIR, exist_ok=True)

    print("=" * 60)
    print("  Conversao TFLite — Student MobileNetV2 0.35")
    print("=" * 60)

    # ── 1. Carregar modelo ────────────────────────────────────
    if not os.path.exists(STUDENT_PATH):
        raise FileNotFoundError(
            f"Modelo nao encontrado: {STUDENT_PATH}\n"
            "Execute distill_student.py primeiro."
        )

    print(f"\n[load] Carregando: {STUDENT_PATH}")
    student = keras.models.load_model(STUDENT_PATH, compile=False)
    n_params = student.count_params()
    print(f"[load] Parametros: {n_params:,}  (~{n_params*4/1e6:.2f} MB fp32)")

    # ── 2. Dataset para calibração ────────────────────────────
    print(f"\n[calib] Calibracao int8 balanceada: {N_CALIB_PER_CLASS} recortes de treino por classe ...")
    _, _, test_ds, _ = build_datasets()
    calib_data = balanced_calibration_set()
    print(f"[calib] {len(calib_data)} amostras coletadas.")

    def representative_dataset():
        for img in calib_data:
            yield [img[np.newaxis].astype(np.float32)]

    # ── 3. Converter fp32 ─────────────────────────────────────
    print("\n[fp32] Convertendo para TFLite fp32 ...")
    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(student)
    tflite_fp32 = conv_fp32.convert()

    fp32_path = os.path.join(TFLITE_DIR, "student_fp32.tflite")
    with open(fp32_path, "wb") as f:
        f.write(tflite_fp32)

    fp32_size = os.path.getsize(fp32_path)
    print(f"[fp32] Salvo: {fp32_path}  ({bytes_to_human(fp32_size)})")

    # ── 4. Converter int8 ─────────────────────────────────────
    print("\n[int8] Convertendo para TFLite int8 (quantizacao pos-treino) ...")
    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(student)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset

    if FLOAT_LAYERS:
        # Quantização seletiva: as camadas em FLOAT_LAYERS ficam em float32
        # (o TFLite Micro insere DEQUANTIZE/QUANTIZE em volta delas).
        # 1ª passada (conversor só int8): descobre os nomes dos tensores das
        # camadas pela coluna tensor_name do dump de estatísticas.
        def small_dataset():
            for img in calib_data[:20]:
                yield [img[np.newaxis].astype(np.float32)]

        conv_probe = tf.lite.TFLiteConverter.from_keras_model(student)
        conv_probe.optimizations = [tf.lite.Optimize.DEFAULT]
        conv_probe.representative_dataset = small_dataset
        conv_probe.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        probe = tf.lite.experimental.QuantizationDebugger(
            converter=conv_probe, debug_dataset=small_dataset)
        probe.run()
        dump = io.StringIO()
        probe.layer_statistics_dump(dump)
        dump.seek(0)
        float_nodes = [
            row["tensor_name"] for row in csv.DictReader(dump)
            if any(f"/{layer}" in row["tensor_name"] for layer in FLOAT_LAYERS)
        ]
        print(f"[int8] Mantendo em float: {', '.join(FLOAT_LAYERS)} ({len(float_nodes)} tensores)")

        conv_int8.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        ]
        debugger = tf.lite.experimental.QuantizationDebugger(
            converter=conv_int8,
            debug_dataset=representative_dataset,
            debug_options=tf.lite.experimental.QuantizationDebugOptions(
                denylisted_nodes=float_nodes,
            ),
        )
        # O debugger ignora inference_input/output_type (e a lista de float
        # é descartada se eles estiverem definidos): gera com I/O float e
        # depois troca a interface para uint8.
        tflite_mixed = debugger.get_nondebug_quantized_model()
    else:
        conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        tflite_mixed = conv_int8.convert()

    # Entrada/saída uint8 (escala de entrada 1.0): a ESP32 passa os pixels RGB 0-255 direto
    tflite_int8 = modify_model_io_type(tflite_mixed, tf.uint8, tf.uint8)

    if FLOAT_LAYERS:
        details = tf.lite.Interpreter(model_content=tflite_int8).get_tensor_details()
        n_float = sum(1 for d in details if d["dtype"] == np.float32
                      and any(f"/{layer}" in d["name"] for layer in FLOAT_LAYERS))
        if n_float == 0:
            raise RuntimeError("Quantização seletiva falhou: nenhuma camada de FLOAT_LAYERS ficou em float32.")
        print(f"[int8] Verificado: {n_float} tensores de FLOAT_LAYERS em float32.")

    int8_path = os.path.join(TFLITE_DIR, f"student_int8{VARIANT_SUFFIX}.tflite")
    with open(int8_path, "wb") as f:
        f.write(tflite_int8)

    int8_size = os.path.getsize(int8_path)
    print(f"[int8] Salvo: {int8_path}  ({bytes_to_human(int8_size)})")

    # ── 5. Gerar array C ──────────────────────────────────────
    print("\n[cc]   Gerando array C para TF Lite for Microcontrollers ...")
    cc_path, h_path = generate_c_array(int8_path, TFLITE_DIR, var_name=C_VAR_NAME)
    print(f"[cc]   {cc_path}")
    print(f"[cc]   {h_path}")
    copy_to_firmware([cc_path, h_path])

    # ── 6. Avaliar accuracy TFLite ────────────────────────────
    print("\n[eval] Avaliando accuracy no conjunto de teste ...")
    print("[eval]   fp32 ...", end=" ", flush=True)
    acc_fp32, f1_fp32 = evaluate_tflite(fp32_path, test_ds)
    print(f"acc {acc_fp32:.4f} | F1 macro {f1_fp32:.4f}")

    print("[eval]   int8 ...", end=" ", flush=True)
    acc_int8, f1_int8 = evaluate_tflite(int8_path, test_ds)
    print(f"acc {acc_int8:.4f} | F1 macro {f1_int8:.4f}")

    acc_drop = (acc_fp32 - acc_int8) * 100

    # ── 7. Relatório ──────────────────────────────────────────
    report_path = os.path.join(TFLITE_DIR, f"tflite_report{VARIANT_SUFFIX}.txt")
    runtime_kb  = 350   # estimativa TFLM para as ops usadas

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 58 + "\n")
        f.write("  TFLite Report — Student MobileNetV2 0.35\n")
        f.write("=" * 58 + "\n\n")
        f.write(f"Modelo Keras:     {n_params:,} params | {n_params*4/1e6:.2f} MB fp32\n\n")
        f.write(f"{'Formato':<20} {'Tamanho':>10}  {'Accuracy teste':>15}  {'F1 macro':>9}\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'TFLite fp32':<20} {bytes_to_human(fp32_size):>10}  {acc_fp32:>14.2%}  {f1_fp32:>9.4f}\n")
        f.write(f"{'TFLite int8':<20} {bytes_to_human(int8_size):>10}  {acc_int8:>14.2%}  {f1_int8:>9.4f}\n")
        f.write(f"\nQueda de accuracy fp32->int8: {acc_drop:+.2f}%\n")
        f.write(f"Compressao int8 vs fp32:      {fp32_size/int8_size:.1f}x\n\n")
        f.write("-" * 50 + "\n")
        f.write("Flash total estimada em MCU (modelo int8 + TFLM runtime)\n\n")
        total_flash = int8_size + runtime_kb * 1024
        f.write(f"  Modelo int8:           {bytes_to_human(int8_size):>10}\n")
        f.write(f"  Runtime TFLM (est.):   {bytes_to_human(runtime_kb*1024):>10}\n")
        f.write(f"  TOTAL FLASH estimada:  {bytes_to_human(total_flash):>10}\n\n")
        f.write(f"RAM para inferencia ({IMG_SIZE[0]}x{IMG_SIZE[1]})\n")
        f.write(f"  Buffer entrada:        {bytes_to_human(IMG_SIZE[0]*IMG_SIZE[1]*3):>10}\n")
        f.write("  Tensor arena:          medir com interpreter.arena_used_bytes() no MCU\n")
        f.write("                         (alocar na PSRAM da ESP32-CAM)\n\n")
        f.write("Alvo: ESP32-CAM (AI-Thinker) — 4 MB flash, 4 MB PSRAM, 520 KB SRAM\n")
        f.write("  Usar particao 'Huge APP' (3 MB) e TFLite Micro com ESP-NN.\n\n")
        if not FLOAT_LAYERS:
            f.write("Quantizacao: 100% int8 (sem camadas em float).\n")
        if FLOAT_LAYERS:
            f.write(f"Quantizacao seletiva: {', '.join(FLOAT_LAYERS)} em float32, resto int8.\n")
        ops = sorted({o["op_name"] for o in tf.lite.Interpreter(model_path=int8_path)._get_ops_details()})  # noqa: SLF001
        f.write(f"Ops para o MicroMutableOpResolver ({len(ops)}): {', '.join(ops)}\n\n")
        f.write(f"Entrada: {IMG_SIZE[0]}x{IMG_SIZE[1]}x3 uint8 RGB 0-255 (sem normalizacao no MCU)\n")
        f.write(f"Saida  : {NUM_CLASSES} classes — {', '.join(CLASS_NAMES)}\n")

    # ── 8. Resumo no console ──────────────────────────────────
    print("\n" + "=" * 58)
    print("  RESUMO")
    print("=" * 58)
    print(f"  TFLite fp32 : {bytes_to_human(fp32_size):>10}  |  accuracy: {acc_fp32:.2%}")
    print(f"  TFLite int8 : {bytes_to_human(int8_size):>10}  |  accuracy: {acc_int8:.2%}  "
          f"(queda: {acc_drop:+.1f}%)")
    print(f"  Compressao  : {fp32_size/int8_size:.1f}x  (fp32 -> int8)")
    print(f"\n  Flash MCU estimada : {bytes_to_human(int8_size + runtime_kb*1024)}")
    print(f"\n  Arquivos salvos em : {TFLITE_DIR}")
    print("=" * 58)
    print(f"\n[done] Relatorio: {report_path}")


if __name__ == "__main__":
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if "--int8-puro" in sys.argv:
        FLOAT_LAYERS   = []
        VARIANT_SUFFIX = MODEL_SUFFIX + "_puro"
        C_VAR_NAME     = "student_model_data_int8" + MODEL_SUFFIX
    main()
