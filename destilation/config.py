"""
config.py — Hiperparâmetros e caminhos centralizados para o pipeline
de destilação de conhecimento no dataset CropAndWeed (variante CropsOrWeed9).

Tarefa: classificação de RECORTES 96x96 (uma planta central por recorte),
pensada para a ESP32-CAM (câmera próxima ao solo, pouca memória).

Teacher : MobileNetV2 (alpha=1.0)  — ~2.3M parâmetros
Student : MobileNetV2 (alpha=0.35) — ~0.4M parâmetros (vai para a ESP32-CAM)
"""
import os

# ──────────────────────────────────────────────
# Caminhos
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do repo

# Variante de entrada, escolhida pela variável de ambiente INPUT_VARIANT:
#   "96"    (padrão) recortes quadrados, entrada 96x96 — modelo principal do artigo
#   "80x60" recortes 4:3, entrada 80x60 (largura x altura), mesma resolução usada por
#           Donskoy et al. (2025) na ESP32-CAM. Usa pastas próprias (data/crops_4x3,
#           checkpoints_80x60) e nomes próprios no firmware: não sobrescreve o modelo 96x96.
INPUT_VARIANT = os.environ.get("INPUT_VARIANT", "96")
if INPUT_VARIANT not in ("96", "80x60"):
    raise ValueError(f"INPUT_VARIANT inválido: {INPUT_VARIANT!r} (use '96' ou '80x60')")
_V80 = INPUT_VARIANT == "80x60"
MODEL_SUFFIX = "_80x60" if _V80 else ""   # sufixo dos arquivos do modelo no firmware

IMAGES_DIR   = os.path.join(BASE_DIR, "data", "images")
BBOXES_DIR   = os.path.join(BASE_DIR, "data", "bboxes", "CropsOrWeed9")
CROPS_DIR    = os.path.join(BASE_DIR, "data", "crops_4x3" if _V80 else "crops")
# checkpoints_v2: não sobrescreve os resultados da versão antiga (imagem inteira 128x128)
CHECKPOINTS  = os.path.join(BASE_DIR, "destilation", "checkpoints_80x60" if _V80 else "checkpoints_v2")
TEACHER_CKPT = os.path.join(CHECKPOINTS, "teacher")
STUDENT_CKPT = os.path.join(CHECKPOINTS, "student")
EVAL_DIR     = os.path.join(CHECKPOINTS, "evaluation")
TFLITE_DIR   = os.path.join(CHECKPOINTS, "tflite")
# Projeto PlatformIO do firmware: convert_tflite.py copia o modelo para lá (src/ e include/)
FIRMWARE_DIR = os.path.join(BASE_DIR, "firmware", "project-crop-weed-classification")

# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
DATASET_VARIANT = "CropsOrWeed9"

# Classe extra "Soil": recortes sem nenhuma planta. No campo, boa parte dos
# quadros da câmera será só terra — o modelo precisa saber dizer isso.
USE_SOIL_CLASS = True
SOIL_PER_IMAGE = 1   # recortes de solo por imagem original

CLASS_NAMES = [
    "Maize",       # 0
    "Sugar beet",  # 1
    "Soy",         # 2
    "Sunflower",   # 3
    "Potato",      # 4
    "Pea",         # 5
    "Bean",        # 6
    "Pumpkin",     # 7
    "Weed",        # 8
] + (["Soil"] if USE_SOIL_CLASS else [])  # 9
NUM_CLASSES       = len(CLASS_NAMES)
SOIL_CLASS        = 9
FALLBACK_LABEL_ID = 255

# Split por sessão de gravação (evita data leakage)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Recortes
# ──────────────────────────────────────────────
CROP_CONTEXT   = 1.5   # altura do recorte = 1.5x o maior lado da bbox
CROP_MIN_SIDE  = 64    # altura mínima, px na imagem original (plantas muito pequenas)
CROP_ASPECT    = 4 / 3 if _V80 else 1.0              # largura / altura do recorte
CROP_SAVE_HW   = (84, 112) if _V80 else (112, 112)   # (altura, largura) salvo em disco;
                                                     # o treino faz random crop -> IMG_SIZE

# ──────────────────────────────────────────────
# Pré-processamento de imagem
# ──────────────────────────────────────────────
# 96x96 cabe na RAM da ESP32-CAM. A entrada do modelo é RGB 0-255;
# a normalização para [-1, 1] do MobileNetV2 fica DENTRO do modelo.
IMG_SIZE   = (60, 80) if _V80 else (96, 96)   # (altura, largura)
BATCH_SIZE = 64

# Amostragem balanceada "suavizada" no treino: prob(classe) ∝ n_classe ** SAMPLING_POWER.
#   1.0 = distribuição natural (Weed domina), 0.0 = totalmente uniforme
#   (Potato seria repetida ~150x por época). 0.5 é o meio-termo.
# Val/teste usam SEMPRE a distribuição natural — a avaliação não é manipulada.
SAMPLING_POWER = 0.5

# ──────────────────────────────────────────────
# Treinamento — Professor (MobileNetV2 alpha=1.0)
# ──────────────────────────────────────────────
TEACHER_HEAD_EPOCHS     = 4    # Fase 1: backbone congelado
TEACHER_FINETUNE_EPOCHS = 20   # Fase 2: fine-tuning
TEACHER_HEAD_LR         = 1e-3
TEACHER_FINETUNE_LR     = 1e-4
TEACHER_UNFREEZE_LAYERS = 100  # MobileNetV2 tem ~154 camadas

# ──────────────────────────────────────────────
# Treinamento — Aluno (MobileNetV2 alpha=0.35) com destilação
# ──────────────────────────────────────────────
STUDENT_EPOCHS  = 30
STUDENT_LR      = 2e-4   # backbone inteiro treinável (BNs em modo inferência)
STUDENT_ALPHA   = 0.35

# Hiperparâmetros de destilação
TEMPERATURE = 4.0   # T: suaviza as distribuições
ALPHA       = 0.5   # peso da loss KL; (1-alpha) = peso CE supervisionada

# ──────────────────────────────────────────────
# Callbacks
# ──────────────────────────────────────────────
# Métrica de seleção do melhor modelo: F1 macro na validação
# (accuracy sozinha engana com 70%+ de Weed).
PATIENCE_EARLY_STOP = 6
