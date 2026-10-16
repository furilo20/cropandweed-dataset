#pragma once
/*
 * web_server — Wi-Fi + página web com o último quadro classificado.
 *
 * O servidor HTTP (esp_http_server) roda numa tarefa própria, então a página
 * continua respondendo enquanto o loop principal faz a inferência (~1,6 s).
 *
 * Rotas:
 *   GET /             página (web_page.h)
 *   GET /frame.jpg    último quadro classificado (o mesmo que o modelo viu)
 *   GET /result.json  resultado + tempos do último quadro
 *   GET /led?on=0|1   LED de flash (ajuda em ambiente escuro)
 */

#include <stddef.h>
#include <stdint.h>

constexpr int kWebTopK = 3;

struct ClassificationResult {
  uint32_t    frameId = 0;
  const char* className[kWebTopK] = {};
  float       prob[kWebTopK] = {};
  int         captureMs = 0;
  int         preprocessMs = 0;
  int         jpegMs = 0;
  int         inferenceMs = 0;
  const char* modelVariant = "";
};

// Conecta no Wi-Fi (STA se include/wifi_secrets.h existir e conectar; senão cria
// a rede própria em modo AP) e inicia o servidor HTTP. Imprime o endereço no Serial.
void webBegin(int flashLedGpio);

// Publica o resultado mais recente. Assume a posse de `jpeg` (alocado com malloc,
// pode ser nullptr se a compressão falhou) e libera o quadro anterior.
void webPublish(uint8_t* jpeg, size_t jpegLen, const ClassificationResult& result);
