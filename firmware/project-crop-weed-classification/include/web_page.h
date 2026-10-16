#pragma once
// Página servida em "/" pelo web_server. Atualiza sozinha: consulta /result.json
// a cada 400 ms e, quando há quadro novo, recarrega /frame.jpg.

static const char kIndexHtml[] = R"rawliteral(<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ESP32-CAM Plantas</title>
<style>
  :root { --bg:#f4f5f2; --card:#fff; --fg:#1d211c; --muted:#6b7268; --line:#e2e5df;
          --crop:#2f8f46; --weed:#c2412d; --soil:#8a6a46; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#151814; --card:#1f231e; --fg:#e8ebe5; --muted:#9aa196; --line:#30362e; }
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
         background:var(--bg); color:var(--fg); }
  main { max-width:560px; margin:0 auto; padding:16px; }
  header { display:flex; align-items:center; justify-content:space-between; margin-bottom:12px; }
  h1 { font-size:18px; margin:0; }
  .dot { width:10px; height:10px; border-radius:50%; background:#999; display:inline-block; margin-right:6px; }
  .dot.on { background:#2f8f46; } .dot.off { background:#c2412d; }
  .status { font-size:13px; color:var(--muted); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px; margin-bottom:12px; }
  .frame { position:relative; width:100%; aspect-ratio:4/3; background:#000; border-radius:8px; overflow:hidden; }
  .frame img { width:100%; height:100%; object-fit:cover; display:block; }
  /* área que o modelo vê: quadrado central (240x240 de 320x240) */
  .roi { position:absolute; top:0; bottom:0; left:12.5%; width:75%;
         border:2px dashed rgba(255,255,255,.85); box-shadow:0 0 0 999px rgba(0,0,0,.35); }
  .label { position:absolute; left:8px; bottom:8px; padding:6px 10px; border-radius:8px;
           font-weight:700; font-size:20px; color:#fff; background:rgba(0,0,0,.6); }
  .bar { margin:8px 0; }
  .bar .row { display:flex; justify-content:space-between; font-size:15px; margin-bottom:4px; }
  .bar .track { height:10px; background:var(--line); border-radius:5px; overflow:hidden; }
  .bar .fill { height:100%; border-radius:5px; transition:width .3s; }
  .meta { display:grid; grid-template-columns:repeat(4,1fr); gap:6px; font-size:12px; color:var(--muted); text-align:center; }
  .meta b { display:block; font-size:15px; color:var(--fg); }
  button { width:100%; padding:12px; font-size:15px; border-radius:10px; border:1px solid var(--line);
           background:var(--card); color:var(--fg); }
  button.on { background:#f2c94c; color:#1d211c; border-color:#f2c94c; }
  footer { font-size:12px; color:var(--muted); text-align:center; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Classificador de plantas</h1>
    <span class="status"><span id="dot" class="dot"></span><span id="conn">conectando…</span></span>
  </header>

  <div class="card">
    <div class="frame">
      <img id="img" alt="Último quadro classificado">
      <div class="roi"></div>
      <div id="label" class="label">—</div>
    </div>
  </div>

  <div class="card" id="bars"></div>

  <div class="card">
    <div class="meta">
      <div><b id="inf">—</b>inferência</div>
      <div><b id="pre">—</b>pré-proc.</div>
      <div><b id="jpg">—</b>JPEG</div>
      <div><b id="frm">—</b>quadro</div>
    </div>
  </div>

  <div class="card"><button id="led">Flash: desligado</button></div>

  <footer>Aponte a câmera para baixo, com a planta no centro do quadrado.<br>
    Modelo: <span id="model">—</span></footer>
</main>

<script>
const PT = { "Maize":"Milho", "Sugar beet":"Beterraba", "Soy":"Soja", "Sunflower":"Girassol",
             "Potato":"Batata", "Pea":"Ervilha", "Bean":"Feijão", "Pumpkin":"Abóbora",
             "Weed":"Erva daninha", "Soil":"Solo" };
const color = c => c === "Weed" ? "var(--weed)" : c === "Soil" ? "var(--soil)" : "var(--crop)";
const $ = id => document.getElementById(id);
let lastFrame = -1, ledOn = false;

function render(j) {
  const t = j.top[0];
  $("label").textContent = `${PT[t.c] || t.c} ${(100 * t.p).toFixed(0)}%`;
  $("label").style.background = color(t.c);
  $("bars").innerHTML = j.top.map(x => `
    <div class="bar"><div class="row"><span>${PT[x.c] || x.c}</span><span>${(100 * x.p).toFixed(1)}%</span></div>
    <div class="track"><div class="fill" style="width:${(100 * x.p).toFixed(1)}%;background:${color(x.c)}"></div></div></div>`).join("");
  $("inf").textContent = (j.ms.inf / 1000).toFixed(2) + " s";
  $("pre").textContent = j.ms.pre + " ms";
  $("jpg").textContent = j.ms.jpg + " ms";
  $("frm").textContent = "#" + j.frame;
  $("model").textContent = j.model;
  setLed(j.led);
}

function setLed(on) {
  ledOn = on;
  $("led").textContent = "Flash: " + (on ? "ligado" : "desligado");
  $("led").classList.toggle("on", on);
}

function online(ok) {
  $("dot").className = "dot " + (ok ? "on" : "off");
  $("conn").textContent = ok ? "ao vivo" : "sem conexão";
}

async function tick() {
  try {
    const j = await (await fetch("/result.json", { cache: "no-store" })).json();
    online(true);
    if (j.frame > 0 && j.frame !== lastFrame) {
      lastFrame = j.frame;
      $("img").src = "/frame.jpg?f=" + j.frame;
      render(j);
    }
  } catch (e) { online(false); }
  setTimeout(tick, 400);
}

$("led").onclick = async () => {
  try { setLed((await (await fetch("/led?on=" + (ledOn ? 0 : 1))).json()).led); } catch (e) {}
};

tick();
</script>
</body>
</html>
)rawliteral";
