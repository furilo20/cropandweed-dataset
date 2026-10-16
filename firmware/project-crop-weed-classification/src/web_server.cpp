#include "web_server.h"

#include <Arduino.h>
#include <WiFi.h>
#include "esp_http_server.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#include "web_page.h"

// Credenciais do Wi-Fi existente (opcional). Copie include/wifi_secrets.h.example
// para include/wifi_secrets.h — esse arquivo fica fora do git.
#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#define HAS_WIFI_SECRETS 1
#else
#define HAS_WIFI_SECRETS 0
#endif

// Rede própria criada pela placa (modo AP) — usada no campo, sem roteador.
static constexpr const char* kApSsid     = "ESP32CAM-Plantas";
static constexpr const char* kApPassword = "plantas123";  // mínimo 8 caracteres
static constexpr uint32_t    kStaTimeoutMs = 10000;

static SemaphoreHandle_t    s_mutex   = nullptr;
static httpd_handle_t       s_server  = nullptr;
static uint8_t*             s_jpeg    = nullptr;
static size_t               s_jpegLen = 0;
static ClassificationResult s_result;
static int                  s_ledGpio = -1;
static bool                 s_ledOn   = false;

// ──────────────────────────────────────────────
// Handlers HTTP (rodam na tarefa do servidor)
// ──────────────────────────────────────────────
static esp_err_t handleIndex(httpd_req_t* req) {
  httpd_resp_set_type(req, "text/html; charset=utf-8");
  return httpd_resp_send(req, kIndexHtml, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t handleFrame(httpd_req_t* req) {
  // Copia o JPEG sob o mutex e envia fora dele, para não travar o loop principal
  xSemaphoreTake(s_mutex, portMAX_DELAY);
  const size_t len = s_jpegLen;
  uint8_t* copy = (s_jpeg != nullptr) ? static_cast<uint8_t*>(ps_malloc(len)) : nullptr;
  if (copy != nullptr) memcpy(copy, s_jpeg, len);
  xSemaphoreGive(s_mutex);

  if (copy == nullptr) {
    httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "Ainda sem quadro");
    return ESP_OK;
  }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  const esp_err_t err = httpd_resp_send(req, reinterpret_cast<const char*>(copy), len);
  free(copy);
  return err;
}

static esp_err_t handleResult(httpd_req_t* req) {
  char json[512];
  xSemaphoreTake(s_mutex, portMAX_DELAY);
  const ClassificationResult r = s_result;
  xSemaphoreGive(s_mutex);

  int n = snprintf(json, sizeof(json), "{\"frame\":%lu,\"uptime\":%lu,\"model\":\"%s\",\"led\":%s,\"top\":[",
                   (unsigned long)r.frameId, (unsigned long)(millis() / 1000), r.modelVariant,
                   s_ledOn ? "true" : "false");
  for (int k = 0; k < kWebTopK && n < (int)sizeof(json); ++k) {
    n += snprintf(json + n, sizeof(json) - n, "%s{\"c\":\"%s\",\"p\":%.4f}", k ? "," : "",
                  r.className[k] ? r.className[k] : "", r.prob[k]);
  }
  if (n < (int)sizeof(json)) {
    snprintf(json + n, sizeof(json) - n, "],\"ms\":{\"cap\":%d,\"pre\":%d,\"jpg\":%d,\"inf\":%d}}",
             r.captureMs, r.preprocessMs, r.jpegMs, r.inferenceMs);
  }
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t handleLed(httpd_req_t* req) {
  char query[32], value[4];
  if (s_ledGpio >= 0 && httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK &&
      httpd_query_key_value(query, "on", value, sizeof(value)) == ESP_OK) {
    s_ledOn = (value[0] == '1');
    digitalWrite(s_ledGpio, s_ledOn ? HIGH : LOW);
  }
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, s_ledOn ? "{\"led\":true}" : "{\"led\":false}", HTTPD_RESP_USE_STRLEN);
}

// ──────────────────────────────────────────────
// Wi-Fi
// ──────────────────────────────────────────────
static void startWifi() {
  WiFi.persistent(false);
  bool connected = false;

#if HAS_WIFI_SECRETS
  Serial.printf("[wifi] Conectando em \"%s\" ...\n", WIFI_STA_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_STA_SSID, WIFI_STA_PASSWORD);
  const uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < kStaTimeoutMs) delay(250);
  connected = (WiFi.status() == WL_CONNECTED);
  if (connected) {
    Serial.printf("[wifi] Conectado. Abra no navegador: http://%s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("[wifi] Nao conectou; criando rede propria (AP).");
    WiFi.disconnect(true);
  }
#endif

  if (!connected) {
    WiFi.mode(WIFI_AP);
    WiFi.softAP(kApSsid, kApPassword);
    Serial.printf("[wifi] Rede \"%s\" (senha \"%s\"). Abra no navegador: http://%s\n", kApSsid,
                  kApPassword, WiFi.softAPIP().toString().c_str());
  }
  WiFi.setSleep(false);  // menor latência na página
}

static void registerUri(const char* uri, esp_err_t (*handler)(httpd_req_t*)) {
  httpd_uri_t u = {};
  u.uri = uri;
  u.method = HTTP_GET;
  u.handler = handler;
  httpd_register_uri_handler(s_server, &u);
}

// ──────────────────────────────────────────────
// API pública
// ──────────────────────────────────────────────
void webBegin(int flashLedGpio) {
  s_ledGpio = flashLedGpio;
  s_mutex = xSemaphoreCreateMutex();
  startWifi();

  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.stack_size = 6144;
  config.lru_purge_enable = true;
  if (httpd_start(&s_server, &config) != ESP_OK) {
    Serial.println("[web] Falha ao iniciar o servidor HTTP");
    return;
  }
  registerUri("/", handleIndex);
  registerUri("/frame.jpg", handleFrame);
  registerUri("/result.json", handleResult);
  registerUri("/led", handleLed);
  Serial.println("[web] Servidor HTTP OK");
}

void webPublish(uint8_t* jpeg, size_t jpegLen, const ClassificationResult& result) {
  xSemaphoreTake(s_mutex, portMAX_DELAY);
  if (jpeg != nullptr) {
    free(s_jpeg);
    s_jpeg = jpeg;
    s_jpegLen = jpegLen;
  }
  s_result = result;
  xSemaphoreGive(s_mutex);
}
