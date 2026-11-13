# Relatório do projeto — Classificação de culturas e ervas daninhas na ESP32-CAM

*Estado em 15/10/2026. Pipeline de treino em `destilation/`, firmware em `firmware/project-crop-weed-classification/`.*

## 1. Resumo

O objetivo é validar se uma **ESP32-CAM** (ESP32 + câmera OV2640, 4 MB de flash, 4 MB de PSRAM)
consegue classificar plantas — 8 culturas, ervas daninhas e solo — a partir da câmera, com
precisão **> 80% sem manipular os dados de avaliação**.

| Item | Resultado |
|---|---|
| Accuracy do modelo que roda na placa (conjunto de teste) | **86,6%** |
| F1 macro (média entre as 10 classes) | **0,717** |
| Tamanho do modelo | **618 KB** (flash) + **353 KB** de memória de trabalho (PSRAM) |
| Tempo por classificação na ESP32-CAM | **~1,6 s** |
| Interface | Serial Monitor + página web pelo Wi-Fi da placa |

**Conclusão até aqui:** a ideia é viável no hardware — o modelo cabe, roda e é preciso no teste.
O ponto fraco é a velocidade (~0,6 classificação/s), limitada pela ESP32 clássica (sem instruções
vetoriais). Ainda falta testar com plantas reais das culturas treinadas.

---

## 2. Histórico: de onde partimos

O projeto começou no Gemini. A versão herdada classificava a **imagem inteira** (1920×1088)
reduzida para 128×128 e tinha:

| Modelo (versão Gemini) | Accuracy | F1 macro |
|---|---|---|
| Professor MobileNetV2 1.0 | 53,2% | 0,125 |
| Aluno MobileNetV2 0.35 | 54,3% | 0,084 |

A accuracy de ~54% era enganosa: o modelo só "chutava" Weed, a classe majoritária. Diagnóstico:

1. **As plantas sumiam na redução.** A planta mediana tem ~46 px; reduzindo 1920×1088 → 128×128
   ela virava ~3 px. Nenhuma técnica de balanceamento resolve isso.
2. **Rótulo ruidoso.** Cada foto recebia a "classe mais frequente", mas 39% das fotos têm mais
   de uma espécie.
3. **Normalização errada.** As imagens entravam em [0, 1]; os pesos ImageNet do MobileNetV2 esperam [-1, 1].
4. **Aluno com backbone 100% congelado**, limitando a destilação.

Os resultados dessa versão continuam em `destilation/checkpoints/` (não foram apagados).

---

## 3. Formulação atual: classificação de recortes

Em vez da imagem inteira, cada **bounding box** do dataset vira um **recorte quadrado** centrado
na planta. Isso simula a câmera da ESP32-CAM apontada para baixo, perto do solo.

| Parâmetro | Valor | Motivo |
|---|---|---|
| Dataset | CropAndWeed, variante **CropsOrWeed9** | 8 culturas + Weed |
| Lado do recorte | **1,5 ×** o maior lado da bbox (mínimo 64 px) | Plantas vizinhas aparecem, como no campo; rótulo = planta central |
| Tamanho salvo em disco | 112×112 (treino faz recorte aleatório → 96×96) | Permite variar a escala no treino |
| Entrada do modelo | **96×96 RGB, valores 0–255** | Cabe na RAM da ESP32-CAM; normalização fica dentro do modelo |
| Bboxes com rótulo 255 (vegetação sem classe) | Ignoradas | Rótulo ambíguo |
| Classe extra **Soil** | 1 recorte de solo por foto, sem tocar nenhuma bbox | No campo, muitos quadros são só terra |
| Split | **Por sessão de gravação** (70/15/15, semente 42) | Evita vazamento entre imagens do mesmo campo/dia |

Script: `destilation/prepare_crops.py` → `data/crops/` + `data/crops/index.csv`.

### 3.1 Distribuição dos recortes (85.986 no total)

| Classe | Treino | Validação | Teste |
|---|---:|---:|---:|
| Maize (milho) | 4.323 | 1.060 | 635 |
| Sugar beet (beterraba) | 4.305 | 528 | 1.328 |
| Soy (soja) | 2.042 | 881 | 1.116 |
| Sunflower (girassol) | 1.342 | 230 | 307 |
| Potato (batata) | **165** | 122 | 84 |
| Pea (ervilha) | 418 | 37 | 166 |
| Bean (feijão) | 689 | 95 | 277 |
| Pumpkin (abóbora) | 467 | 73 | 75 |
| Weed (erva daninha) | 40.725 | 8.980 | 7.818 |
| Soil (solo) | 5.300 | 1.268 | 1.130 |
| **Total** | **59.776** | **13.274** | **12.936** |

Sessões: 639 treino / 136 validação / 138 teste (5.305 / 1.268 / 1.132 fotos originais).

**Atenção:** Weed é 67% de todos os recortes (68% no treino, 60% no teste). Um modelo que só respondesse "Weed" teria 60% de
accuracy no teste — por isso o projeto acompanha **F1 macro** e **accuracy balanceada**, que dão
peso igual a todas as classes.

---

## 4. Treinamento

Ambiente: Windows 10, CPU Intel i5-7500 (sem GPU utilizável), 17 GB RAM, Python 3.13,
TensorFlow 2.20 / Keras 3. Execução: `destilation/run_pipeline.cmd`.

### 4.1 Pipeline de dados (`destilation/dataset.py`)

**Amostragem de treino suavizada:** probabilidade de cada classe ∝ n<sup>0,5</sup>
(`SAMPLING_POWER = 0.5`). Fica entre a distribuição natural e a uniforme, sem repetir à exaustão
as classes raras. **Validação e teste usam sempre a distribuição natural.**

| Classe | % natural (treino) | % amostrada |
|---|---:|---:|
| Weed | 68,1% | 35,5% |
| Soil | 8,9% | 12,8% |
| Maize | 7,2% | 11,6% |
| Sugar beet | 7,2% | 11,5% |
| Soy | 3,4% | 7,9% |
| Sunflower | 2,2% | 6,4% |
| Bean | 1,2% | 4,6% |
| Pumpkin | 0,8% | 3,8% |
| Pea | 0,7% | 3,6% |
| Potato | 0,3% | 2,3% |

**Augmentation (só no treino):**

| Transformação | Faixa |
|---|---|
| Recorte aleatório | 75–100% do lado (84–112 px de 112) → redimensiona para 96×96 |
| Rotação | múltiplos de 90° (vista de cima) |
| Espelhamento | horizontal (com a rotação cobre todas as orientações) |
| Brilho | ±0,2 |
| Contraste | 0,7–1,3 |
| Saturação | 0,7–1,3 |
| Matiz | ±0,03 |

Validação/teste: recorte de 112 redimensionado para 96 (bilinear), sem augmentation.
Uma época = 59.776 amostras = 934 lotes de 64.

### 4.2 Professor — MobileNetV2 α=1.0 (`train_teacher.py`)

**Arquitetura:** Rescaling ([0,255] → [-1,1]) → MobileNetV2 1.0 (ImageNet, 96×96, BatchNorms
sempre em modo inferência) → GlobalAveragePooling → Dense 256 → BatchNorm → ReLU → Dropout 0,4 →
Dense 10 (logits). **2.589.514 parâmetros.**

| Hiperparâmetro | Fase 1 (cabeça) | Fase 2 (fine-tuning) |
|---|---|---|
| Camadas treináveis | só a cabeça | + últimas 100 do backbone (66 treináveis, BNs congeladas) |
| Épocas (máx.) | 4 | 20 |
| Otimizador / LR inicial | Adam 1e-3 | Adam 1e-4 |
| Loss | Cross-entropy | Cross-entropy |
| Redução de LR | ×0,5 após 2 épocas sem melhorar o F1 macro de validação | idem (mínimo 1e-7) |
| Early stopping | 6 épocas sem melhorar o F1 macro (restaura o melhor) | idem |
| Seleção do modelo | **maior F1 macro na validação** | idem |

**Execução real** (~5 h, 04/10 10:48–15:52):

| Época | Fase | val acc | val F1 macro | val acc. balanc. | LR |
|---:|---|---:|---:|---:|---|
| 1 | 1 | 0,743 | 0,455 | 0,570 | 1e-3 |
| 2 | 1 | 0,756 | 0,467 | 0,575 | 1e-3 |
| 3 | 1 | 0,776 | 0,494 | 0,606 | 1e-3 |
| 4 | 1 | 0,768 | 0,501 | 0,613 | 1e-3 |
| 1 | 2 | 0,807 | 0,549 | 0,639 | 1e-4 |
| 2 | 2 | 0,832 | 0,633 | 0,687 | 1e-4 |
| 3 | 2 | 0,776 | 0,596 | 0,675 | 1e-4 |
| 4 | 2 | 0,861 | 0,641 | 0,736 | 1e-4 |
| 5 | 2 | 0,826 | 0,634 | 0,700 | 1e-4 |
| 6 | 2 | 0,824 | 0,596 | 0,746 | 1e-4 |
| 7 | 2 | 0,825 | 0,604 | 0,736 | 5e-5 |
| 8 | 2 | 0,845 | 0,594 | 0,715 | 5e-5 |
| 9 | 2 | 0,875 | 0,647 | 0,705 | 2,5e-5 |
| 10 | 2 | 0,879 | 0,675 | 0,720 | 2,5e-5 |
| 11 | 2 | 0,875 | 0,671 | 0,732 | 2,5e-5 |
| 12 | 2 | 0,854 | 0,630 | 0,702 | 2,5e-5 |
| **13** | **2** | **0,880** | **0,680** | **0,721** | 1,25e-5 |
| 14 | 2 | 0,879 | 0,660 | 0,733 | 1,25e-5 |
| 15 | 2 | 0,874 | 0,647 | 0,721 | 1,25e-5 |
| 16 | 2 | 0,873 | 0,660 | 0,737 | 6,25e-6 |
| 17 | 2 | 0,880 | 0,664 | 0,728 | 6,25e-6 |
| 18 | 2 | 0,879 | 0,661 | 0,723 | 3,1e-6 |
| 19 | 2 | 0,878 | 0,665 | 0,732 | 3,1e-6 |

Early stopping na época 19 da fase 2 → **modelo final = época 13** (val F1 macro 0,680).
*Obs.:* a fase 2 foi interrompida depois da época 1 por limite de tempo da ferramenta e retomada
com `train_teacher.py --resume` a partir do checkpoint — o histórico acima é contínuo.

### 4.3 Aluno — MobileNetV2 α=0.35 com destilação (`distill_student.py`)

**Arquitetura:** Rescaling → MobileNetV2 0.35 (ImageNet, 96×96, **backbone inteiro treinável**,
BatchNorms em modo inferência) → GlobalAveragePooling → Dropout 0,2 → Dense 10.
**423.018 parâmetros** (6,1× menor que o professor). A camada densa intermediária foi removida
para economizar flash.

**Loss de destilação:**

  L = α · T² · KL( softmax(z<sub>prof</sub>/T) ‖ softmax(z<sub>aluno</sub>/T) ) + (1 − α) · CE(y, z<sub>aluno</sub>)

| Hiperparâmetro | Valor |
|---|---|
| Temperatura T | 4,0 |
| α (peso da destilação) | 0,5 |
| Otimizador / LR inicial | Adam **2e-4** |
| Épocas (máx.) | 30 |
| Redução de LR | ×0,5 após 2 épocas sem melhorar o F1 macro de validação |
| Early stopping | 6 épocas sem melhorar o F1 macro |
| Seleção | maior F1 macro na validação (pesos salvos a cada melhora) |

**Tentativas:**

| Tentativa | O que aconteceu | Correção |
|---|---|---|
| 1 | Erro no primeiro passo (método `_losses` colidia com atributo interno do Keras) | Renomeado para `_compute_losses` |
| 2 (LR 5e-4, BNs treinando) | Validação piorou a cada época (F1 0,478 → 0,412 → 0,329) enquanto o treino melhorava | BatchNorms do MobileNetV2 no Keras usam momentum 0,999: as médias móveis não acompanham pesos mudando rápido. Solução: BNs em modo inferência + LR 2e-4 |
| **3 (final)** | Convergiu normalmente (~9 h, 04/10 17:31 → 05/10 02:28, ~25 min/época) | — |

**Execução final:**

| Época | val acc | val F1 macro | val acc. balanc. | LR |
|---:|---:|---:|---:|---|
| 1 | 0,741 | 0,422 | 0,418 | 2e-4 |
| 2 | 0,790 | 0,539 | 0,547 | 2e-4 |
| 3 | 0,832 | 0,576 | 0,637 | 2e-4 |
| 4 | 0,837 | 0,547 | 0,570 | 2e-4 |
| 5 | 0,851 | 0,559 | 0,613 | 2e-4 |
| 6 | 0,853 | 0,584 | 0,621 | 1e-4 |
| 7 | 0,865 | 0,611 | 0,645 | 1e-4 |
| 8 | 0,858 | 0,603 | 0,653 | 1e-4 |
| 9 | 0,851 | 0,595 | 0,655 | 1e-4 |
| 10 | 0,866 | 0,622 | 0,675 | 5e-5 |
| 11 | 0,858 | 0,599 | 0,666 | 5e-5 |
| 12 | 0,864 | 0,604 | 0,679 | 5e-5 |
| 13 | 0,868 | 0,629 | 0,679 | 2,5e-5 |
| 14 | 0,866 | 0,622 | 0,679 | 2,5e-5 |
| **15** | **0,872** | **0,632** | **0,674** | 2,5e-5 |
| 16 | 0,866 | 0,618 | 0,682 | 2,5e-5 |
| 17 | 0,870 | 0,632 | 0,683 | 2,5e-5 |
| 18 | 0,869 | 0,625 | 0,677 | 1,25e-5 |
| 19 | 0,866 | 0,619 | 0,686 | 1,25e-5 |
| 20 | 0,868 | 0,625 | 0,684 | 6,25e-6 |
| 21 | 0,869 | 0,622 | 0,676 | 6,25e-6 |

Early stopping na época 21 → **modelo final = época 15** (val F1 macro 0,632).

---

## 5. Resultados no conjunto de teste

Teste = 138 sessões nunca vistas, 12.936 recortes, **distribuição natural** de classes.

### 5.1 Comparação geral

| Modelo | Parâmetros / tamanho | Accuracy | Acc. balanceada | F1 macro |
|---|---|---:|---:|---:|
| Gemini — aluno (imagem inteira) | 576 mil | 54,3% | — | 0,084 |
| Professor | 2,59 M | **88,0%** | 75,5% | **0,745** |
| Aluno (Keras / TFLite fp32) | 423 mil · 1,6 MB | 86,5% | 73,0% | 0,713 |
| **Aluno TFLite misto (na placa)** | **618 KB** | **86,6%** | — | **0,717** |
| Aluno TFLite 100% int8 | 617 KB | 84,8% | — | 0,642 |

### 5.2 F1 por classe

| Classe | Professor | Aluno fp32 | **Misto (placa)** | 100% int8 |
|---|---:|---:|---:|---:|
| Maize | 0,849 | 0,856 | 0,845 | 0,798 |
| Sugar beet | 0,837 | 0,822 | 0,825 | 0,816 |
| Soy | 0,695 | 0,602 | 0,614 | 0,640 |
| Sunflower | 0,748 | 0,680 | 0,681 | 0,633 |
| Potato | 0,571 | 0,616 | 0,614 | 0,256 |
| Pea | 0,777 | 0,745 | 0,757 | 0,648 |
| Bean | 0,424 | 0,347 | 0,349 | 0,264 |
| Pumpkin | 0,647 | 0,580 | 0,599 | 0,555 |
| Weed | 0,930 | 0,923 | 0,925 | 0,907 |
| Soil | 0,966 | 0,956 | 0,957 | 0,906 |
| **Macro** | **0,745** | **0,713** | **0,717** | **0,642** |

**Pontos fortes:** Weed, Soil, Maize, Sugar beet (F1 > 0,82).
**Pontos fracos:** **Bean** (confundido com outras leguminosas), **Soy** (recall ~0,48 — o modelo
deixa passar muita soja), **Potato** e **Pumpkin** (poucos exemplos de treino: 165 e 467).

Arquivos: `destilation/checkpoints_v2/evaluation/` (matrizes de confusão, gráfico comparativo,
`summary.txt`) e `checkpoints_v2/tflite/tflite_report*.txt`.

### 5.3 Ablação: aluno sem destilação

Mesmo aluno, dados, sampling, augmentation, Adam (LR 2e-4), schedule e parada antecipada — só
com a cross-entropy dos rótulos (`python distill_student.py --no-kd`, saída em
`checkpoints_v2/student_nokd/`).

- Melhor validação: F1 macro **0,597** na época 20 (com destilação: 0,632 na época 15). Parou por
  early stopping na época 26. ~21 min/época na CPU (≈9 h no total).
- O treino foi **interrompido uma vez** (PC desligado) após a época 10 e retomado com
  `resume_nokd.cmd` (`--no-kd --resume`): pesos da melhor época (8), LR 5e-5 e contadores de
  paciência restaurados; só o estado interno do Adam recomeçou zerado.

| Teste | Accuracy | Acc. balanceada | F1 macro |
|---|---:|---:|---:|
| Aluno **com** destilação (fp32) | 0,865 | 0,730 | 0,713 |
| Aluno **sem** destilação (fp32) | 0,859 | 0,726 | 0,686 |

F1 por classe (com − sem): Potato **+0,214**, Pumpkin **+0,098**, Maize +0,023, Weed +0,008,
Soil +0,003, Sugar beet / Sunflower / Pea ≈ 0, Bean −0,012, Soy **−0,063**.

### 5.4 Intervalos de confiança (bootstrap por sessão)

`destilation/bootstrap_ci.py` → `checkpoints_v2/evaluation/bootstrap_ci.txt`. Sorteia as 138
sessões de teste com reposição (2.000 vezes), porque recortes da mesma sessão são correlacionados.
O F1 macro de cada reamostragem usa só as classes presentes nela. Diferenças são **pareadas**
(mesmas reamostragens); *p* = fração das reamostragens em que a diferença é ≤ 0.

| Modelo | Accuracy (IC 95%) | F1 macro (IC 95%) |
|---|---|---|
| Professor | 0,880 [0,835; 0,918] | 0,744 [0,636; 0,789] |
| Aluno destilado fp32 | 0,865 [0,808; 0,911] | 0,713 [0,602; 0,768] |
| Aluno sem destilação fp32 | 0,859 [0,812; 0,898] | 0,686 [0,599; 0,736] |
| Aluno misto (na placa) | 0,866 [0,810; 0,911] | 0,717 [0,605; 0,771] |
| Aluno int8 puro | 0,848 [0,797; 0,890] | 0,642 [0,565; 0,690] |

| Diferença pareada | Δ F1 macro (IC 95%) | p |
|---|---|---|
| Com − sem destilação | +0,027 [−0,015; +0,046] | 0,17 → **não significativa** |
| Misto − int8 puro | +0,074 [+0,024; +0,096] | < 0,001 → significativa |
| Professor − aluno | +0,032 [+0,009; +0,052] | 0,005 → significativa |

**Leitura:** a quantização seletiva é o passo decisivo para a precisão na placa. A destilação
ajuda (+0,027), sobretudo em Potato e Pumpkin, mas essas classes aparecem em só 3 e 2 sessões do
teste (Pea 2, Bean 6), então o ganho não é estatisticamente confirmado. Os ICs largos (±0,08)
vêm dessas classes raras.

---

## 6. Conversão para o microcontrolador (`convert_tflite.py`)

| Etapa | Detalhe |
|---|---|
| Calibração int8 | 60 recortes de treino **por classe** (600), sem augmentation |
| Quantização | Pós-treino, pesos e ativações int8 |
| **Quantização seletiva** | `Conv1` + `expanded_conv` (3 primeiras camadas) mantidas em **float32** |
| Entrada | uint8 96×96×3, escala 1,0, zero 0 → pixel RGB entra direto |
| Saída | uint8 (10 logits), escala 0,1049, zero 101 |
| Ops necessárias | ADD, CONV_2D, DEPTHWISE_CONV_2D, DEQUANTIZE, FULLY_CONNECTED, MEAN, MUL, QUANTIZE |

**Por que seletiva:** o int8 puro derrubava o F1 macro de 0,713 para 0,64 (recall de Potato
0,54 → 0,18). Calibração balanceada não resolveu. O `QuantizationDebugger` mostrou que a perda
vinha dos **pesos do primeiro bloco** (depthwise inicial com faixas de valores muito diferentes por
canal). Com esse bloco em float o modelo recupera 100% da precisão, com o mesmo tamanho.

Saídas: `checkpoints_v2/tflite/` — `student_int8.tflite` (misto, padrão),
`student_int8_puro.tflite`, `student_fp32.tflite` e os arrays C, copiados automaticamente para
o firmware. Variante 100% int8: `python convert_tflite.py --int8-puro`.

---

## 7. Firmware (`firmware/project-crop-weed-classification/`)

### 7.1 Plataforma

| Item | Versão |
|---|---|
| Placa | AI Thinker ESP32-CAM + base USB **ESP32-CAM-MB** (CH340, COM3) |
| IDE | VS Code + PlatformIO (Core 6.2.0) |
| Plataforma | **pioarduino** 55.3.312 (o `espressif32` oficial parou no core Arduino 2.x) |
| Framework | Arduino-ESP32 **3.3.12** |
| Inferência | **esp-tflite-micro 1.4.0** + **esp-nn 1.3.2** (já inclusos no core) |
| Partição | Huge APP (3 MB) |

Ambientes no `platformio.ini`: **`esp32cam`** (modelo misto, padrão) e `esp32cam_int8` (100% int8).

### 7.2 Funcionamento

1. Captura **RGB565 320×240** (2 buffers na PSRAM, sempre o quadro mais recente).
2. Recorta o **quadrado central 240×240** e reduz para **96×96 bilinear** — mesma interpolação do
   treino (validado em Python: diferença máx. de 1 nível de cor, mesma classe em 40/40 imagens).
3. Comprime o mesmo quadro em JPEG (qualidade 80) para a página.
4. Inferência com o tensor arena (400 KB) na PSRAM.
5. Softmax → top-3 → Serial + página web.

| Arquivo | Função |
|---|---|
| `src/main.cpp` | Câmera, pré-processamento, modelo, profiler, loop |
| `src/web_server.cpp` · `include/web_server.h` | Wi-Fi + servidor HTTP (tarefa própria) |
| `include/web_page.h` | Página (HTML/CSS/JS embutido) |
| `src/student_model_data*.cpp` · `include/student_model_data*.h` | Modelos (gerados, não editar) |
| `include/wifi_secrets.h.example` | Modelo para conectar em rede existente (o real fica fora do git) |

### 7.3 Página web (fase B)

- Wi-Fi: a placa cria a rede **ESP32CAM-Plantas** (senha `plantas123`) → **http://192.168.4.1**.
  Com `include/wifi_secrets.h`, conecta na rede indicada (cai para AP se falhar em 10 s).
- Mostra o **quadro exato que foi classificado**, com o quadrado da área que o modelo vê, a classe
  principal em português, as barras do top-3, os tempos e um botão para o LED de flash.
- Rotas: `/`, `/frame.jpg`, `/result.json`, `/led?on=0|1`.
- Testada com simulador local no navegador; **ainda não testada na placa**.

### 7.4 Medições na placa

| Medida | Misto (padrão) | 100% int8 |
|---|---:|---:|
| Tensor arena usado | 353 KB | 200 KB |
| Pré-processamento | 26 ms | 26 ms |
| **Inferência** | **~1.567 ms** | **~1.282 ms** |
| Flash total (com Wi-Fi) | 1,79 MB de 3 MB | 1,79 MB |
| RAM interna livre após iniciar (fase A) | 263 KB | 263 KB |

Tempo por operação (modelo misto): CONV_2D 1.095 ms (70%), DEPTHWISE_CONV_2D 339 ms (22%),
ADD 53 ms, DEQUANTIZE 30 ms, QUANTIZE 18 ms, MEAN 16 ms, MUL 15 ms, FULLY_CONNECTED 2 ms.

**Decisão:** manter o modelo **misto** — o 100% int8 é só 18% mais rápido e perde 0,075 de F1 macro.

**Validações feitas:** ordem dos bytes do RGB565 confirmada (big-endian: diferença entre
vizinhos 11 vs 90 invertido); teste com suculenta → "Weed" 92–98% (correto: qualquer planta fora
das 8 culturas é erva daninha). Imagem interna escura (brilho médio ~52/255) — o modelo foi
treinado com luz do dia.

---

## 8. Limitações conhecidas

1. **Velocidade:** ~1,6 s/classificação. 70–76% do tempo está nas convoluções 1×1; a ESP32
   clássica não tem SIMD (as otimizações rápidas do ESP-NN são para ESP32-S3).
2. **Classes fracas:** Bean, Soy, Potato e Pumpkin (poucos dados ou parecidas entre si).
3. **Domínio:** treinado com fotos do dataset (câmera de qualidade, luz do dia); a OV2640 tem
   cores e ruído diferentes — **a precisão em campo precisa ser medida**.
4. **Enquadramento:** o modelo espera uma planta no centro ocupando ~2/3 do quadro.
5. **Classe "Weed" é "qualquer planta fora das 8 culturas"** — não identifica a espécie da erva.
6. **Teste pequeno para classes raras:** Pumpkin e Pea em 2 das 138 sessões de teste, Potato em 3,
   Bean em 6 — o F1 dessas classes (e o ganho da destilação) tem incerteza alta.

## 9. Próximos passos sugeridos

| Prioridade | Ação |
|---|---|
| Alta | Testar na placa a página web e com mudas reais das culturas (feijão, milho germinados) |
| Alta | Medir precisão em campo com fotos da própria ESP32-CAM (e usá-las para ajuste fino) |
| Média | Retreinar com entrada 80×80 ou 64×64 (≈1,4–2,2× mais rápido) e medir a perda de precisão |
| Média | Avaliar ESP32-S3 (ex.: XIAO ESP32S3 Sense): tipicamente 5–10× mais rápido com o mesmo modelo |
| Baixa | Mais dados para Bean/Potato/Pumpkin; reduzir o arena para ~380 KB |

## 10. Como reproduzir

```powershell
cd destilation
python -X utf8 prepare_crops.py            # 1x: gera data/crops (~20 min)
run_pipeline.cmd                           # professor -> aluno -> avaliação -> TFLite
#   run_pipeline.cmd --resume   retoma o fine-tuning do professor
#   run_pipeline.cmd --student  professor pronto: começa pela destilação
python -X utf8 convert_tflite.py --int8-puro   # opcional: variante 100% int8
python -X utf8 distill_student.py --no-kd      # ablação sem destilação (--resume retoma)
python -X utf8 bootstrap_ci.py                 # ICs por sessão + diferenças pareadas
```

Firmware: abrir `firmware/project-crop-weed-classification` no VS Code → ✓ Build → → Upload →
Serial Monitor (115200). Rodar no PowerShell/cmd (o Git Bash não é suportado pelas ferramentas
da Espressif).
