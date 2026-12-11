# esp32cam — firmware do classificador

Firmware da ESP32-CAM (AI Thinker) que classifica a imagem da câmera em 10
classes (8 culturas + Weed + Soil) com o modelo destilado em `destilation/`.
Projeto **PlatformIO** com framework **Arduino**.

**Fase A (atual):** resultado só no Serial Monitor — serve para validar que o
modelo cabe e roda, e medir tempo de inferência e memória.

## Estrutura

```
firmware/project-crop-weed-classification/
├── platformio.ini               ← placa, plataforma, partição, monitor serial
├── src/main.cpp                 ← captura → recorte central → 96x96 → inferência → Serial
├── src/student_model_data.cpp   ← modelo TFLite (618 KB)            ┐ gerados por
└── include/student_model_data.h ← tamanho da entrada + nomes das classes ┘ convert_tflite.py
```

Quando o modelo for retreinado, rode `destilation/convert_tflite.py`: ele copia
os arquivos novos do modelo para `src/` e `include/` automaticamente.
**Não edite `student_model_data.*` à mão.**

## Plataforma

O `platformio.ini` usa a plataforma **pioarduino** (fork comunitário do
`espressif32`), porque o `espressif32` oficial do PlatformIO parou no core
Arduino 2.x. O core Arduino 3.3.x do pioarduino já traz, pré-compilados:

- **esp-tflite-micro 1.4.0** (TensorFlow Lite Micro da Espressif)
- **esp-nn 1.3.2** (otimizações de conv/depthwise para ESP32)
- **esp32-camera** (driver da câmera)

Nenhuma biblioteca extra é necessária (não use a "TensorFlowLite_ESP32", que
está descontinuada).

Requer **PlatformIO Core ≥ 6.2.0** (já atualizado nesta máquina).

## Compilar e gravar (VS Code)

1. Abra a pasta `firmware/project-crop-weed-classification` no VS Code (extensão PlatformIO IDE).
   A primeira compilação baixa a plataforma e o compilador (~10 min).
2. **Build:** ícone ✓ na barra inferior (ou `Ctrl+Alt+B`).
3. **Gravar:** a ESP32-CAM não tem USB próprio — use a base **ESP32-CAM-MB**
   ou um adaptador USB-serial (FTDI): TX→U0R, RX→U0T, GND, 5V e
   **IO0 ligado ao GND** para entrar em modo de gravação.
   Clique em → (Upload). Com FTDI: depois de gravar, solte o IO0 do GND e aperte RESET.
4. **Serial Monitor:** ícone de tomada (115200 baud já configurado).

> Compilando pelo terminal: use PowerShell ou cmd. No **Git Bash** a instalação
> das ferramentas da Espressif falha ("MSys/Mingw is not supported").

Uso de memória do build atual: Flash 1,12 MB de 3 MB (35,7 %), RAM estática 34 KB.

## Ambientes (env) e modo sem web

| env | modelo | web (Wi-Fi + página) |
|---|---|---|
| `esp32cam` | misto (1º bloco float + int8) | sim |
| `esp32cam_int8` | 100% int8 | sim |
| `esp32cam_80x60` | entrada 80x60, misto | sim |
| `esp32cam_noweb` | misto | **não** |
| `esp32cam_int8_noweb` | 100% int8 | **não** |
| `esp32cam_80x60_noweb` | entrada 80x60, misto | **não** |

Os ambientes `*_noweb` (flag `-DNO_WEB`) servem para **medir consumo**: Wi-Fi e
Bluetooth não são ligados, não há servidor HTTP nem compressão JPEG
(`web_server.cpp` nem é compilado) e o LED de flash (GPIO4) fica travado em LOW.
O resultado sai só no Serial, com o tempo total de cada quadro:

```
[modo] SEM WEB: Wi-Fi/BT desligados, sem JPEG, LED flash (GPIO4) em LOW
#12    Weed         87.3%  | Soil 8.1%, Maize 2.0%  || cap  12 ms  pre  45 ms  jpg   0 ms  inf  900 ms  total  960 ms  t=25310 ms
```

Para medir: grave o env `_noweb`, deixe estabilizar ~30 s e anote a corrente
média na fonte. Para isolar a placa, meça com o adaptador USB-serial
desconectado (ou só GND + TX ligados) e alimente pelo pino 5V.

## Saída esperada

```
=== ESP32-CAM | classificador de culturas / ervas daninhas ===
[mem] inicio: heap interno livre ... KB | PSRAM livre ... KB
[cam] Camera OK (RGB565 320x240)
[tflm] Modelo OK: 633144 bytes | 10 classes
[tflm] Arena usada: ... KB de 1024 KB
...
Weed         87.3%  | Soil 8.1%, Maize 2.0%  || cap  12 ms  pre  45 ms  inf  900 ms
```

Anote para a próxima etapa:
- **Arena usada** → dá para reduzir `kTensorArenaSize` para esse valor + ~10 %
- **inf ... ms** → tempo de inferência
- **[dbg] RGB medio** (a cada 10 quadros) → com a câmera apontada para
  solo/plantas os valores devem ser coerentes com a cena (ex.: solo marrom R > B).
  Se parecerem aleatórios, a ordem dos bytes do RGB565 está invertida.

## Como usar no campo

O modelo foi treinado com **recortes centrados em uma planta**, com ~1,5× o
tamanho dela de margem. Aponte a câmera para baixo, perto do solo, com a planta
de interesse no **centro** do quadro (o firmware usa só o quadrado central).
Plantas vizinhas na borda são esperadas — o rótulo é sempre o da planta central.

## Erros comuns

| Mensagem | Causa provável |
|---|---|
| `Camera nao inicializou` | cabo flat da câmera solto / mal encaixado |
| `PSRAM nao encontrada` | placa sem PSRAM (clone) |
| `AllocateTensors falhou` | aumentar `kTensorArenaSize` em `main.cpp` |
| `Brownout detector was triggered` | alimentação fraca — fonte 5 V ≥ 2 A, cabo curto |
| `...dessincronizados` | `student_model_data.*` de outro modelo — rode `convert_tflite.py` |
| `Failed to connect to ESP32` | IO0 não está no GND durante o upload |
