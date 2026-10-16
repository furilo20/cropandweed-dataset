/*
 * esp32cam — classificação de culturas / ervas daninhas na ESP32-CAM
 *
 * Placa : AI Thinker ESP32-CAM (4 MB flash, 4 MB PSRAM)
 * Core  : Arduino-ESP32 3.x via PlatformIO/pioarduino (inclui esp-tflite-micro + ESP-NN e o driver da câmera)
 * Modelo: MobileNetV2 0.35 destilado, 96x96 RGB -> 10 classes (student_model_data.*,
 *         gerado por destilation/convert_tflite.py)
 *
 * Fase A: resultado só no Serial Monitor (115200 baud).
 *   - captura RGB565 320x240 -> recorte quadrado central -> 96x96 bilinear
 *     (mesma interpolação do tf.image.resize usado no treino)
 *   - inferência e top-3 com probabilidade
 *   - tempos de captura / pré-processamento / inferência e uso de memória
 */

#include <Arduino.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "student_model_data.h"

// ──────────────────────────────────────────────
// Configuração
// ──────────────────────────────────────────────
// Começa folgado; depois de ver "arena usada" no Serial, dá para reduzir.
constexpr size_t   kTensorArenaSize = 1024 * 1024;
constexpr uint32_t kIntervalMs      = 1000;  // intervalo entre classificações
constexpr int      kTopK            = 3;
// Imprime a cor média do quadro a cada N classificações (0 = desliga).
// Serve para conferir a ordem dos bytes do RGB565: em solo/plantas o
// verde e o vermelho devem dominar; valores "aleatórios" indicam bytes trocados.
constexpr int      kRgbDebugEvery   = 10;

// ──────────────────────────────────────────────
// Pinos da câmera — AI Thinker ESP32-CAM
// ──────────────────────────────────────────────
#define PWDN_GPIO_NUM   32
#define RESET_GPIO_NUM  -1
#define XCLK_GPIO_NUM    0
#define SIOD_GPIO_NUM   26
#define SIOC_GPIO_NUM   27
#define Y9_GPIO_NUM     35
#define Y8_GPIO_NUM     34
#define Y7_GPIO_NUM     39
#define Y6_GPIO_NUM     36
#define Y5_GPIO_NUM     21
#define Y4_GPIO_NUM     19
#define Y3_GPIO_NUM     18
#define Y2_GPIO_NUM      5
#define VSYNC_GPIO_NUM  25
#define HREF_GPIO_NUM   23
#define PCLK_GPIO_NUM   22
#define FLASH_LED_GPIO   4

// ──────────────────────────────────────────────
// Estado global
// ──────────────────────────────────────────────
static uint8_t*                 g_arena       = nullptr;
static tflite::MicroInterpreter* g_interpreter = nullptr;
static TfLiteTensor*            g_input       = nullptr;
static TfLiteTensor*            g_output      = nullptr;
static uint32_t                 g_lastRun     = 0;
static uint32_t                 g_count       = 0;

// Para em caso de erro fatal, repetindo a mensagem (fica visível ao abrir o Serial depois).
[[noreturn]] static void fatal(const char* msg) {
  while (true) {
    Serial.printf("[ERRO] %s\n", msg);
    delay(3000);
  }
}

static void printMemory(const char* label) {
  Serial.printf("[mem] %s: heap interno livre %u KB | PSRAM livre %u KB\n", label,
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

// ──────────────────────────────────────────────
// Câmera
// ──────────────────────────────────────────────
static void initCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM;  c.pin_d1 = Y3_GPIO_NUM;
  c.pin_d2 = Y4_GPIO_NUM;  c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM;  c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM;  c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk     = XCLK_GPIO_NUM;
  c.pin_pclk     = PCLK_GPIO_NUM;
  c.pin_vsync    = VSYNC_GPIO_NUM;
  c.pin_href     = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM;
  c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn     = PWDN_GPIO_NUM;
  c.pin_reset    = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_RGB565;   // sem JPEG: evita decodificar no MCU
  c.frame_size   = FRAMESIZE_QVGA;     // 320x240 -> recorte 240x240 -> 96x96
  c.fb_count     = 2;                  // 2 buffers + GRAB_LATEST = quadro sempre atual
  c.fb_location  = CAMERA_FB_IN_PSRAM;
  c.grab_mode    = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("[cam] esp_camera_init falhou: 0x%x\n", err);
    fatal("Camera nao inicializou (confira a placa selecionada e o cabo da camera)");
  }
  Serial.println("[cam] Camera OK (RGB565 320x240)");
}

// ──────────────────────────────────────────────
// Pré-processamento: RGB565 -> recorte central -> 96x96 RGB888 (bilinear)
// ──────────────────────────────────────────────
// O driver da câmera entrega RGB565 big-endian (byte alto primeiro),
// igual ao conversor do próprio esp32-camera.
static inline void rgb565At(const uint8_t* buf, int width, int x, int y, float rgb[3]) {
  const int i = 2 * (y * width + x);
  const uint16_t p = (uint16_t(buf[i]) << 8) | buf[i + 1];
  const uint8_t r5 = (p >> 11) & 0x1F, g6 = (p >> 5) & 0x3F, b5 = p & 0x1F;
  rgb[0] = float((r5 << 3) | (r5 >> 2));
  rgb[1] = float((g6 << 2) | (g6 >> 4));
  rgb[2] = float((b5 << 3) | (b5 >> 2));
}

static void preprocess(const camera_fb_t* fb, uint8_t* dst) {
  const int W = fb->width, H = fb->height;
  const int side = min(W, H);
  const int x0 = (W - side) / 2, y0 = (H - side) / 2;
  const float scale = float(side) / kModelInputWidth;

  for (int oy = 0; oy < kModelInputHeight; ++oy) {
    // half-pixel centers, como o tf.image.resize do TF2
    float sy = (oy + 0.5f) * scale - 0.5f;
    sy = constrain(sy, 0.0f, float(side - 1));
    const int   iy0 = int(sy);
    const int   iy1 = min(iy0 + 1, side - 1);
    const float fy  = sy - iy0;

    for (int ox = 0; ox < kModelInputWidth; ++ox) {
      float sx = (ox + 0.5f) * scale - 0.5f;
      sx = constrain(sx, 0.0f, float(side - 1));
      const int   ix0 = int(sx);
      const int   ix1 = min(ix0 + 1, side - 1);
      const float fx  = sx - ix0;

      float p00[3], p01[3], p10[3], p11[3];
      rgb565At(fb->buf, W, x0 + ix0, y0 + iy0, p00);
      rgb565At(fb->buf, W, x0 + ix1, y0 + iy0, p01);
      rgb565At(fb->buf, W, x0 + ix0, y0 + iy1, p10);
      rgb565At(fb->buf, W, x0 + ix1, y0 + iy1, p11);

      uint8_t* out = dst + 3 * (oy * kModelInputWidth + ox);
      for (int ch = 0; ch < 3; ++ch) {
        const float top = p00[ch] + fx * (p01[ch] - p00[ch]);
        const float bot = p10[ch] + fx * (p11[ch] - p10[ch]);
        out[ch] = uint8_t(top + fy * (bot - top) + 0.5f);
      }
    }
  }
}

// ──────────────────────────────────────────────
// Modelo
// ──────────────────────────────────────────────
static void initModel() {
  const tflite::Model* model = tflite::GetModel(student_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    fatal("Versao do schema do modelo diferente da do TFLite Micro");
  }

  // As 8 ops do modelo (lista em checkpoints_v2/tflite/tflite_report.txt)
  static tflite::MicroMutableOpResolver<8> resolver;
  if (resolver.AddAdd() != kTfLiteOk || resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddDepthwiseConv2D() != kTfLiteOk || resolver.AddDequantize() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk || resolver.AddMean() != kTfLiteOk ||
      resolver.AddMul() != kTfLiteOk || resolver.AddQuantize() != kTfLiteOk) {
    fatal("Falha ao registrar as ops do modelo");
  }

  // Tensor arena na PSRAM (a SRAM interna de 520 KB não comporta as ativações)
  g_arena = static_cast<uint8_t*>(
      heap_caps_aligned_alloc(16, kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (g_arena == nullptr) {
    fatal("Sem PSRAM para o tensor arena (PSRAM habilitada nas opcoes da placa?)");
  }

  static tflite::MicroInterpreter interpreter(model, resolver, g_arena, kTensorArenaSize);
  g_interpreter = &interpreter;
  if (g_interpreter->AllocateTensors() != kTfLiteOk) {
    fatal("AllocateTensors falhou (aumente kTensorArenaSize)");
  }

  g_input  = g_interpreter->input(0);
  g_output = g_interpreter->output(0);
  if (g_input->type != kTfLiteUInt8 || g_input->dims->size != 4 ||
      g_input->dims->data[1] != kModelInputHeight || g_input->dims->data[2] != kModelInputWidth ||
      g_input->dims->data[3] != 3) {
    fatal("Entrada do modelo nao e uint8 1x96x96x3 (modelo e firmware dessincronizados?)");
  }
  if (g_output->type != kTfLiteUInt8 || g_output->dims->data[1] != kModelNumClasses) {
    fatal("Saida do modelo inesperada (modelo e firmware dessincronizados?)");
  }

  Serial.printf("[tflm] Modelo OK: %u bytes | %d classes\n", student_model_data_len, kModelNumClasses);
  Serial.printf("[tflm] Arena usada: %u KB de %u KB\n",
                (unsigned)(g_interpreter->arena_used_bytes() / 1024),
                (unsigned)(kTensorArenaSize / 1024));
}

// Logits uint8 -> probabilidades (softmax)
static void outputProbabilities(float probs[kModelNumClasses]) {
  const float scale = g_output->params.scale;
  const int   zero  = g_output->params.zero_point;
  float maxLogit = -1e9f;
  for (int i = 0; i < kModelNumClasses; ++i) {
    probs[i] = (int(g_output->data.uint8[i]) - zero) * scale;
    maxLogit = max(maxLogit, probs[i]);
  }
  float sum = 0.0f;
  for (int i = 0; i < kModelNumClasses; ++i) {
    probs[i] = expf(probs[i] - maxLogit);
    sum += probs[i];
  }
  for (int i = 0; i < kModelNumClasses; ++i) probs[i] /= sum;
}

static void printRgbMean(const uint8_t* img) {
  uint32_t sum[3] = {0, 0, 0};
  const int n = kModelInputWidth * kModelInputHeight;
  for (int i = 0; i < n; ++i) {
    sum[0] += img[3 * i]; sum[1] += img[3 * i + 1]; sum[2] += img[3 * i + 2];
  }
  Serial.printf("[dbg] RGB medio do quadro: R=%u G=%u B=%u\n",
                (unsigned)(sum[0] / n), (unsigned)(sum[1] / n), (unsigned)(sum[2] / n));
}

// ──────────────────────────────────────────────
// Arduino
// ──────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== ESP32-CAM | classificador de culturas / ervas daninhas ===");

  pinMode(FLASH_LED_GPIO, OUTPUT);
  digitalWrite(FLASH_LED_GPIO, LOW);  // LED de flash desligado

  if (!psramFound()) {
    fatal("PSRAM nao encontrada (Tools > PSRAM: Enabled)");
  }
  printMemory("inicio");

  initCamera();
  initModel();
  printMemory("pronto");

  Serial.println("\nSaida: top-3 classes | tempos de captura / pre-processamento / inferencia\n");
}

void loop() {
  if (millis() - g_lastRun < kIntervalMs) return;
  g_lastRun = millis();

  const int64_t t0 = esp_timer_get_time();
  camera_fb_t* fb = esp_camera_fb_get();
  if (fb == nullptr) {
    Serial.println("[cam] Falha na captura");
    return;
  }
  const int64_t t1 = esp_timer_get_time();

  preprocess(fb, g_input->data.uint8);
  esp_camera_fb_return(fb);
  const int64_t t2 = esp_timer_get_time();

  // antes do Invoke: o TFLM pode reaproveitar a memória da entrada durante a inferência
  if (kRgbDebugEvery > 0 && (++g_count % kRgbDebugEvery) == 0) {
    printRgbMean(g_input->data.uint8);
  }

  if (g_interpreter->Invoke() != kTfLiteOk) {
    Serial.println("[tflm] Invoke falhou");
    return;
  }
  const int64_t t3 = esp_timer_get_time();

  float probs[kModelNumClasses];
  outputProbabilities(probs);

  // top-K
  int top[kTopK];
  bool used[kModelNumClasses] = {false};
  for (int k = 0; k < kTopK; ++k) {
    int best = -1;
    for (int i = 0; i < kModelNumClasses; ++i) {
      if (!used[i] && (best < 0 || probs[i] > probs[best])) best = i;
    }
    top[k] = best;
    used[best] = true;
  }

  Serial.printf("%-11s %5.1f%%  | %s %.1f%%, %s %.1f%%  || cap %3d ms  pre %3d ms  inf %4d ms\n",
                kModelClassNames[top[0]], 100.0f * probs[top[0]],
                kModelClassNames[top[1]], 100.0f * probs[top[1]],
                kModelClassNames[top[2]], 100.0f * probs[top[2]],
                int((t1 - t0) / 1000), int((t2 - t1) / 1000), int((t3 - t2) / 1000));
}
