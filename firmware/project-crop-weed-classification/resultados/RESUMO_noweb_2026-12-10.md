# Resumo — firmware sem web (NO_WEB), 10/12/2026

Placa: AI Thinker ESP32-CAM (240 MHz, 4 MB PSRAM), core Arduino-ESP32 3.3.12.
Modo sem web: Wi-Fi/BT desligados, sem JPEG/HTTP, LED de flash (GPIO4) em LOW.
Logs completos: `log_<env>_2026-12-10.txt` nesta pasta.

Médias em regime (quadro #1 excluído, pois roda com o profiler ligado).
Período = intervalo entre quadros consecutivos (coluna `t=`).

| env | modelo | entrada | quadros | pre (ms) | inferência (ms) | total (ms) | período (ms) | FPS | arena (KB) |
|---|---|---|---|---|---|---|---|---|---|
| `esp32cam_noweb` | misto (1º bloco float + int8) | 96x96 | 20 | 25,1 | 1568,8 ± 4,5 | 1594,6 | 1606,6 | 0,62 | 353 |
| `esp32cam_int8_noweb` | 100% int8 | 96x96 | 15 | 25,6 | 1288,0 ± 5,3 | 1314,2 | 1326,5 | 0,75 | 200 |
| `esp32cam_80x60_noweb` | misto | 80x60 | 20 | 15,0 | 880,1 ± 0,5 | 895,7 | 1000,1* | 1,00* | 215 |

\* O 80x60 termina o quadro em ~896 ms e fica ~104 ms ocioso até o próximo,
porque o firmware limita a 1 classificação por segundo (`kIntervalMs = 1000`).
Sem esse limite seriam ~1,12 FPS. Os outros dois são mais lentos que 1 s e rodam sem pausa.

Captura: 0 ms em todos (modo `GRAB_LATEST`, o quadro já está pronto no buffer).
Memória em todos: heap interno livre 237 KB e PSRAM livre 3393 KB depois da inicialização.

## Ganhos de velocidade (inferência)

- int8 vs misto (96x96): 1568,8 / 1288,0 = **1,22x** mais rápido (−17,9%).
- 80x60 vs misto 96x96: 1568,8 / 880,1 = **1,78x** mais rápido (−43,9%).

## Perfil por operador (1ª inferência, ms e % do Invoke)

| operador | misto 96x96 | int8 96x96 | misto 80x60 |
|---|---|---|---|
| CONV_2D (x35) | 1094,7 (69,5%) | 977,1 (76,2%) | 624,5 (70,9%) |
| DEPTHWISE_CONV_2D (x17) | 338,1 (21,5%) | 216,0 (16,9%) | 177,6 (20,2%) |
| ADD (x11) | 57,4 (3,6%) | 53,7 (4,2%) | 30,2 (3,4%) |
| DEQUANTIZE | 32,4 (2,1%) | — | 16,4 (1,9%) |
| QUANTIZE | 18,0 (1,1%, x3) | 2,9 (0,2%, x2) | 9,6 (1,1%, x3) |
| MUL | 16,3 (1,0%) | 15,3 (1,2%) | 8,5 (1,0%) |
| MEAN | 15,9 (1,0%) | 14,0 (1,1%) | 11,2 (1,3%) |
| FULLY_CONNECTED | 1,9 (0,1%) | 1,9 (0,1%) | 1,9 (0,2%) |

Convoluções (CONV_2D + DEPTHWISE) somam 91–93% do tempo nos três.
No int8 o ganho vem principalmente do DEPTHWISE (−36%) e do CONV_2D (−11%),
e some o par DEQUANTIZE/QUANTIZE do primeiro bloco em float.

## Observações

- A variação entre quadros é muito pequena (desvio < 0,5%), então a latência é estável.
- As predições não servem para comparar acurácia: cada env foi gravado com a câmera
  numa cena diferente (o misto viu Weed com ~99,6%, os outros oscilaram entre Weed e Soil).
- Para a corrente: com o 80x60 a placa fica ~10% do tempo ociosa por causa do limite de
  1 s, então a corrente média dele não é comparável diretamente com os outros. Para
  comparar, use energia por inferência (abaixo) ou zere `kIntervalMs`.

## Consumo (preencher após a medição)

Medição na fonte de bancada, 5 V, sem web, conversor USB-serial desconectado.

| env | corrente média (mA) | potência (W) = 5 V × I | energia por inferência (J) = P × t_inf |
|---|---|---|---|
| `esp32cam_noweb` | | | P × 1,569 s |
| `esp32cam_int8_noweb` | | | P × 1,288 s |
| `esp32cam_80x60_noweb` | | | P × 0,880 s |

Referência: com web, firmware misto, 220 mA medidos; o artigo usa 180 mA nominal.
