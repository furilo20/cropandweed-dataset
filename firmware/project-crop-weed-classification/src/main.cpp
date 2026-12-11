/*
 * esp32cam — classificação de culturas / ervas daninhas na ESP32-CAM
 *
 * Placa : AI Thinker ESP32-CAM (4 MB flash, 4 MB PSRAM)
 * Core  : Arduino-ESP32 3.x via PlatformIO/pioarduino (inclui esp-tflite-micro + ESP-NN e o driver da câmera)
 * Modelo: MobileNetV2 0.35 destilado, 96x96 RGB -> 10 classes (student_model_data.*,
 *         gerado por destilation/convert_tflite.py)
 *
 * Fluxo de cada quadro:
 *   captura RGB565 320x240 -> recorte central na proporção do modelo -> 96x96 ou 80x60 bilinear
 *   (mesma interpolação do tf.image.resize do treino) -> inferência -> top-3
 *
 * Saídas:
 *   - Serial Monitor (115200 baud): resultado, tempos e memória
 *   - Fase B: página web (web_server.cpp) com o quadro classificado e o top-3
 *
 * Modo sem web (-DNO_WEB, ambientes *_noweb no platformio.ini): para medir consumo.
 *   Wi-Fi e Bluetooth nunca são ligados, não há servidor HTTP nem compressão JPEG,
 *   e o LED de flash (GPIO4) fica preso em LOW. Saída só pelo Serial.
 */

#include <Arduino.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "img_converters.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "web_server.h"

#if defined(NO_WEB)
#include "esp_bt.h"
#include "esp_wifi.h"
#include "driver/gpio.h"
#endif

// Variante do modelo, escolhida pelo ambiente do PlatformIO (platformio.ini):
//   esp32cam      -> misto: 1º bloco em float, resto int8 (F1 macro 0.717 no teste)
//   esp32cam_int8 -> 100% int8, mais rápido no MCU      (F1 macro 0.642 no teste)
//   esp32cam_80x60 -> entrada 80x60 (quadro 4:3 inteiro), misto (F1 macro 0.640 no teste)
// O array do modelo não usado é descartado pelo linker.
#if defined(MODEL_80X60)
#include "student_model_data_80x60.h"
#define MODEL_DATA     student_model_data_80x60
#define MODEL_DATA_LEN student_model_data_80x60_len
#define MODEL_VARIANT  "80x60 misto (comparacao Donskoy et al.)"
#elif defined(MODEL_INT8_PURO)
#include "student_model_data_int8.h"
#define MODEL_DATA     student_model_data_int8
#define MODEL_DATA_LEN student_model_data_int8_len
#define MODEL_VARIANT  "100% int8"
#else
#include "student_model_data.h"
#define MODEL_DATA     student_model_data
#define MODEL_DATA_LEN student_model_data_len
#define MODEL_VARIANT  "misto (1o bloco float + int8)"
#endif

// ──────────────────────────────────────────────
// Configuração
// ──────────────────────────────────────────────
// Medido na placa (modelo misto): 353 KB usados -> 400 KB com folga.
constexpr size_t   kTensorArenaSize = 400 * 1024;
// Mostra o tempo por tipo de operação na 1ª inferência e depois a cada N (0 = só a 1ª).
constexpr int      kProfileEvery    = 0;
constexpr uint32_t kIntervalMs      = 1000;  // intervalo entre classificações
constexpr int      kTopK            = 3;
static_assert(kTopK == kWebTopK, "top-K do Serial e da pagina devem ser iguais");
// Qualidade do JPEG enviado para a página (0-100). ~10 KB por quadro em 80.
constexpr uint8_t  kJpegQuality     = 80;
// Ordem dos bytes do RGB565 vindo da câmera: false = big-endian (byte alto primeiro).
// Confirmado na placa (OV2640): big-endian -> dif. vizinhos ~11 vs ~90 invertido.
constexpr bool     kSwapRgb565Bytes = false;
// Roda o diagnóstico da ordem dos bytes a cada N classificações (0 = desliga).
constexpr int      kByteOrderDebugEvery = 0;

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
static uint32_t                 g_inferences  = 0;

// ──────────────────────────────────────────────
// Profiler mínimo: soma o tempo de cada tipo de operação (CONV_2D, ...).
// O tflite::MicroProfiler padrão reserva ~115 KB fixos de RAM interna.
// ──────────────────────────────────────────────
class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  // Desligado, custa ~zero; ligado só nas inferências que vão ser mostradas.
  bool enabled = false;

  uint32_t BeginEvent(const char* tag) override {
    if (!enabled) return 0;
    const uint32_t h = next_++ % kMaxOpen;
    openTag_[h]   = tag;
    openStart_[h] = esp_timer_get_time();
    return h;
  }

  void EndEvent(uint32_t h) override {
    if (!enabled) return;
    const int64_t dt = esp_timer_get_time() - openStart_[h];
    int i = 0;
    while (i < numTags_ && strcmp(tags_[i], openTag_[h]) != 0) ++i;
    if (i == numTags_) {
      if (numTags_ == kMaxTags) return;
      tags_[numTags_++] = openTag_[h];
    }
    totalUs_[i] += dt;
    ++count_[i];
  }

  void reset() {
    for (int i = 0; i < numTags_; ++i) { totalUs_[i] = 0; count_[i] = 0; }
    numTags_ = 0;
    next_ = 0;
  }

  void print(int64_t invokeUs) const {
    Serial.println("[prof] tempo por tipo de operacao:");
    for (int i = 0; i < numTags_; ++i) {
      Serial.printf("[prof]   %-20s x%-3d %7.1f ms  %5.1f%%\n", tags_[i], count_[i],
                    totalUs_[i] / 1000.0, 100.0 * totalUs_[i] / invokeUs);
    }
  }

 private:
  static constexpr int kMaxOpen = 8;
  static constexpr int kMaxTags = 24;
  const char* openTag_[kMaxOpen] = {};
  int64_t     openStart_[kMaxOpen] = {};
  uint32_t    next_ = 0;
  const char* tags_[kMaxTags] = {};
  int64_t     totalUs_[kMaxTags] = {};
  int         count_[kMaxTags] = {};
  int         numTags_ = 0;
};

static OpProfiler g_profiler;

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
  c.frame_size   = FRAMESIZE_QVGA;     // 320x240 -> 240x240 -> 96x96, ou inteiro -> 80x60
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
// Pré-processamento: RGB565 -> recorte central -> entrada do modelo RGB888 (bilinear)
// ──────────────────────────────────────────────
// O driver da câmera entrega RGB565 big-endian (byte alto primeiro),
// igual ao conversor do próprio esp32-camera.
static inline void rgb565At(const uint8_t* buf, int width, int x, int y, float rgb[3]) {
  const int i = 2 * (y * width + x);
  const uint16_t p = kSwapRgb565Bytes ? (uint16_t(buf[i + 1]) << 8) | buf[i]
                                      : (uint16_t(buf[i]) << 8) | buf[i + 1];
  const uint8_t r5 = (p >> 11) & 0x1F, g6 = (p >> 5) & 0x3F, b5 = p & 0x1F;
  rgb[0] = float((r5 << 3) | (r5 >> 2));
  rgb[1] = float((g6 << 2) | (g6 >> 4));
  rgb[2] = float((b5 << 3) | (b5 >> 2));
}

static void preprocess(const camera_fb_t* fb, uint8_t* dst) {
  const int W = fb->width, H = fb->height;
  // Maior retângulo central com a proporção da entrada do modelo:
  // 96x96 -> quadrado 240x240; 80x60 (4:3) -> o quadro 320x240 inteiro.
  int cropW = W, cropH = H;
  if (W * kModelInputHeight > H * kModelInputWidth) cropW = H * kModelInputWidth / kModelInputHeight;
  else                                              cropH = W * kModelInputHeight / kModelInputWidth;
  const int x0 = (W - cropW) / 2, y0 = (H - cropH) / 2;
  const float scaleX = float(cropW) / kModelInputWidth;
  const float scaleY = float(cropH) / kModelInputHeight;

  for (int oy = 0; oy < kModelInputHeight; ++oy) {
    // half-pixel centers, como o tf.image.resize do TF2
    float sy = (oy + 0.5f) * scaleY - 0.5f;
    sy = constrain(sy, 0.0f, float(cropH - 1));
    const int   iy0 = int(sy);
    const int   iy1 = min(iy0 + 1, cropH - 1);
    const float fy  = sy - iy0;

    for (int ox = 0; ox < kModelInputWidth; ++ox) {
      float sx = (ox + 0.5f) * scaleX - 0.5f;
      sx = constrain(sx, 0.0f, float(cropW - 1));
      const int   ix0 = int(sx);
      const int   ix1 = min(ix0 + 1, cropW - 1);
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
  const tflite::Model* model = tflite::GetModel(MODEL_DATA);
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

  static tflite::MicroInterpreter interpreter(model, resolver, g_arena, kTensorArenaSize,
                                              /*resource_variables=*/nullptr, &g_profiler);
  g_interpreter = &interpreter;
  if (g_interpreter->AllocateTensors() != kTfLiteOk) {
    fatal("AllocateTensors falhou (aumente kTensorArenaSize)");
  }

  g_input  = g_interpreter->input(0);
  g_output = g_interpreter->output(0);
  if (g_input->type != kTfLiteUInt8 || g_input->dims->size != 4 ||
      g_input->dims->data[1] != kModelInputHeight || g_input->dims->data[2] != kModelInputWidth ||
      g_input->dims->data[3] != 3) {
    fatal("Entrada do modelo diferente do header (modelo e firmware dessincronizados?)");
  }
  if (g_output->type != kTfLiteUInt8 || g_output->dims->data[1] != kModelNumClasses) {
    fatal("Saida do modelo inesperada (modelo e firmware dessincronizados?)");
  }

  Serial.printf("[tflm] Modelo OK: %s | %u bytes | %d classes\n", MODEL_VARIANT, MODEL_DATA_LEN,
                kModelNumClasses);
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

// Diagnóstico da ordem dos bytes do RGB565. Com a ordem certa, pixels vizinhos
// têm brilho parecido; com a ordem errada a imagem vira ruído e a diferença
// média entre vizinhos fica bem maior. Mede as duas ordens no mesmo quadro.
static void checkByteOrder(const camera_fb_t* fb) {
  const int W = fb->width, H = fb->height;
  double diff[2] = {0, 0};
  uint64_t rgbSum[2][3] = {{0, 0, 0}, {0, 0, 0}};
  uint32_t n = 0;

  for (int y = 0; y < H; y += 2) {
    const uint8_t* row = fb->buf + 2 * y * W;
    int prevLum[2] = {-1, -1};
    for (int x = 0; x < W; ++x) {
      const uint8_t b0 = row[2 * x], b1 = row[2 * x + 1];
      const uint16_t p[2] = {uint16_t((b0 << 8) | b1),   // big-endian (atual)
                             uint16_t((b1 << 8) | b0)};  // little-endian
      for (int o = 0; o < 2; ++o) {
        const int r = ((p[o] >> 11) & 0x1F) << 3, g = ((p[o] >> 5) & 0x3F) << 2, b = (p[o] & 0x1F) << 3;
        const int lum = r + 2 * g + b;
        if (prevLum[o] >= 0) diff[o] += abs(lum - prevLum[o]);
        prevLum[o] = lum;
        rgbSum[o][0] += r; rgbSum[o][1] += g; rgbSum[o][2] += b;
      }
      ++n;
    }
  }
  for (int o = 0; o < 2; ++o) diff[o] /= n;

  Serial.printf("[dbg] RGB565 big-endian   : RGB medio (%3u,%3u,%3u)  dif. vizinhos %.1f\n",
                (unsigned)(rgbSum[0][0] / n), (unsigned)(rgbSum[0][1] / n), (unsigned)(rgbSum[0][2] / n), diff[0]);
  Serial.printf("[dbg] RGB565 little-endian: RGB medio (%3u,%3u,%3u)  dif. vizinhos %.1f\n",
                (unsigned)(rgbSum[1][0] / n), (unsigned)(rgbSum[1][1] / n), (unsigned)(rgbSum[1][2] / n), diff[1]);
  const bool currentIsBig = !kSwapRgb565Bytes;
  const bool bigLooksRight = diff[0] < diff[1];
  Serial.printf("[dbg] -> ordem provavel: %s | em uso: %s %s\n",
                bigLooksRight ? "big-endian" : "little-endian",
                currentIsBig ? "big-endian" : "little-endian",
                (bigLooksRight == currentIsBig) ? "(OK)" : "(TROCAR kSwapRgb565Bytes!)");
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

#if defined(NO_WEB)
  // Rádios desligados: o Wi-Fi nunca é iniciado (esp_wifi_stop só garante) e o
  // controlador BT é liberado. O LED de flash fica travado em LOW.
  esp_wifi_stop();
  esp_bt_controller_disable();
  esp_bt_controller_mem_release(ESP_BT_MODE_BTDM);
  gpio_hold_en(static_cast<gpio_num_t>(FLASH_LED_GPIO));
  Serial.println("[modo] SEM WEB: Wi-Fi/BT desligados, sem JPEG, LED flash (GPIO4) em LOW");
#endif

  if (!psramFound()) {
    fatal("PSRAM nao encontrada (Tools > PSRAM: Enabled)");
  }
  printMemory("inicio");

  initCamera();
  initModel();
#if !defined(NO_WEB)
  webBegin(FLASH_LED_GPIO);
#endif
  printMemory("pronto");

  Serial.println("\nSaida: top-3 classes | tempos de captura / pre-processamento / JPEG / inferencia / total\n");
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
  const int64_t t2 = esp_timer_get_time();

  // JPEG do mesmo quadro para a página (o que o modelo viu). Precisa do fb.
  uint8_t* jpeg = nullptr;
  size_t jpegLen = 0;
#if !defined(NO_WEB)
  if (!frame2jpg(fb, kJpegQuality, &jpeg, &jpegLen)) {
    jpeg = nullptr;
    jpegLen = 0;
  }
#endif
  const int64_t t3 = esp_timer_get_time();

  if (kByteOrderDebugEvery > 0 && (++g_count % kByteOrderDebugEvery) == 0) {
    checkByteOrder(fb);
  }
  esp_camera_fb_return(fb);

  const bool profile = (g_inferences == 0) || (kProfileEvery > 0 && g_inferences % kProfileEvery == 0);
  g_profiler.reset();
  g_profiler.enabled = profile;
  const int64_t t4 = esp_timer_get_time();
  if (g_interpreter->Invoke() != kTfLiteOk) {
    Serial.println("[tflm] Invoke falhou");
    free(jpeg);
    return;
  }
  const int64_t t5 = esp_timer_get_time();
  g_profiler.enabled = false;
  ++g_inferences;
  if (profile) g_profiler.print(t5 - t4);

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

  ClassificationResult result;
  result.frameId      = g_inferences;
  result.captureMs    = int((t1 - t0) / 1000);
  result.preprocessMs = int((t2 - t1) / 1000);
  result.jpegMs       = int((t3 - t2) / 1000);
  result.inferenceMs  = int((t5 - t4) / 1000);
  result.modelVariant = MODEL_VARIANT;
  for (int k = 0; k < kTopK; ++k) {
    result.className[k] = kModelClassNames[top[k]];
    result.prob[k]      = probs[top[k]];
  }
#if !defined(NO_WEB)
  webPublish(jpeg, jpegLen, result);  // a página passa a ser dona do jpeg
#endif
  const int totalMs = int((esp_timer_get_time() - t0) / 1000);

  Serial.printf("#%-5lu %-11s %5.1f%%  | %s %.1f%%, %s %.1f%%  || cap %3d ms  pre %3d ms  jpg %3d ms  inf %4d ms  total %4d ms  t=%lu ms\n",
                (unsigned long)g_inferences,
                result.className[0], 100.0f * result.prob[0],
                result.className[1], 100.0f * result.prob[1],
                result.className[2], 100.0f * result.prob[2],
                result.captureMs, result.preprocessMs, result.jpegMs, result.inferenceMs,
                totalMs, (unsigned long)millis());
}
