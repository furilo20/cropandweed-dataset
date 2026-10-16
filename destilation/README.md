# Destilação de Conhecimento — CropAndWeed (CropsOrWeed9) → ESP32-CAM

Pipeline de **Knowledge Distillation** para classificar plantas em recortes **96×96**,
pensado para rodar numa **ESP32-CAM** com a câmera próxima ao solo.

- **Teacher**: MobileNetV2 (alpha=1.0) — ~2.6M parâmetros
- **Student**: MobileNetV2 (alpha=0.35) — ~0.42M parâmetros (~6× menor, vai para o MCU)
- **Classes**: 8 culturas + Weed + Soil (recorte sem planta)

## Por que recortes (v2)

A versão anterior classificava a **imagem inteira** (1920×1088) reduzida para 128×128.
A planta mediana do dataset tem ~46 px, ou seja, virava ~3 px após a redução, e o
rótulo "classe dominante" estava errado em ~39% das imagens (várias espécies por foto).
Resultado: o modelo só aprendia a chutar "Weed" (F1 macro ~0,1).

Na v2, cada bounding box vira um recorte quadrado com 1,5× de contexto (plantas
vizinhas aparecem, como no campo), rotulado pela planta central. O split continua
**por sessão de gravação** e o teste usa a **distribuição natural** de classes —
nada é manipulado na avaliação. Métrica de seleção: **F1 macro** na validação.

Os resultados antigos ficam em `checkpoints/`; os novos em `checkpoints_v2/`.

---

## ⚙️ Ativando a GPU (GTX 1050 Ti no Windows)

> O TensorFlow 2.20+ no Windows **não inclui CUDA embutido via pip**.
> É necessário instalar manualmente o CUDA Toolkit e cuDNN.

### Passo 1 — Instalar CUDA Toolkit 12.3

1. Baixe em: https://developer.nvidia.com/cuda-12-3-0-download-archive  
   Selecione: **Windows → x86_64 → 11 → exe (local)**
2. Instale com as opções padrão (≈3 GB)
3. Reinicie o computador

### Passo 2 — Instalar cuDNN 8.9 para CUDA 12

1. Crie conta em https://developer.nvidia.com/cudnn (gratuito)
2. Baixe **cuDNN v8.9.7 for CUDA 12.x → Windows x64**
3. Extraia e copie os arquivos:
   ```
   bin\        → C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin\
   include\    → C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\include\
   lib\x64\    → C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\lib\x64\
   ```
4. Adicione ao PATH do sistema:
   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\libnvvp
   ```

### Passo 3 — Instalar Python 3.11 e TF com CUDA

> O TF com GPU no Windows funciona **apenas com Python ≤ 3.11**.
> Você tem Python 3.13 — precisa criar um ambiente separado.

```powershell
# Instalar Python 3.11 (se não tiver)
# Baixe em: https://www.python.org/downloads/release/python-31111/

# Criar ambiente virtual com Python 3.11
py -3.11 -m venv d:\Repos\cropandweed-dataset\venv_gpu
d:\Repos\cropandweed-dataset\venv_gpu\Scripts\activate

# Instalar dependências
pip install tensorflow==2.15.0
pip install scikit-learn matplotlib numpy pandas
```

### Verificar se a GPU foi detectada

```powershell
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# Deve mostrar: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

---

## 🚀 Execução

```powershell
cd d:\Repos\cropandweed-dataset\cropandweed-dataset\destilation

# 0. Gerar os recortes (uma vez só) -> data/crops/
python -X utf8 prepare_crops.py

# 1. Treinar o Professor (MobileNetV2 1.0)
python -X utf8 train_teacher.py

# 2. Destilar o Aluno (MobileNetV2 0.35)
python -X utf8 distill_student.py

# 3. Avaliar no conjunto de teste
python -X utf8 evaluate.py

# 4. Converter para TFLite int8 + array C para a ESP32-CAM
python -X utf8 convert_tflite.py
```

> A entrada do modelo é **RGB uint8 0-255**. A normalização do MobileNetV2 está
> dentro do modelo; na ESP32 basta redimensionar o quadro da câmera para 96×96.

---

## 📦 Requisitos

```bash
pip install tensorflow scikit-learn matplotlib numpy pillow
```
