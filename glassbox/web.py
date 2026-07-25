"""
web.py -- a local dashboard for exploring Glassbox in the browser.

    python -m glassbox.web        # then open http://localhost:8000

What it does:
  - Pick an architecture (GPT-2 style vs Llama style) and size, then TRAIN a
    small model live, with the loss streaming in as it happens (Server-Sent
    Events) -- you watch it learn.
  - GENERATE text from a prompt with a temperature control.
  - VISUALIZE attention: the per-head heatmaps (from interpret.py) rendered
    inline, so you can see what the model learned to attend to.

Standard library only (http.server) -- no framework, no build step. Training a
tiny model is a few seconds on a CPU, which is why this works live.

HONEST NOTE: this dashboard's rendered appearance can't be verified from a
headless sandbox; the backend (training, generation, attention data, valid SVG)
is tested, but the visual is confirmed by opening it in a browser.

Scope: trains its own small model in-process (no GPU, no external model). It's
an exploration tool for the from-scratch model, mirroring the RAG/Crucible
dashboards in spirit.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .model import GPT
from .data import CharDataset, generate_cached
from .interpret import attention_svg, summarize_head


# A small built-in training text so the dashboard needs no upload.
SAMPLE_TEXT = (
    "to be or not to be that is the question "
    "whether tis nobler in the mind to suffer "
    "the slings and arrows of outrageous fortune "
) * 40

# The server keeps the most recently trained model in memory so generate/
# visualize can use it. Guarded by a lock since requests are threaded.
_STATE = {"model": None, "dataset": None, "arch": None}
_LOCK = threading.Lock()


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Glassbox</title>
<style>
  :root{
    --bg:#0d0f13;--panel:#161a22;--panel2:#1d222c;--line:#2a2f3a;--text:#e6e9ef;
    --muted:#98a0b0;--accent:#5e9bff;--accent2:#3ecf8e;--bad:#ff5c6c;
    --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    --sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);font-family:var(--sans)}
  header{padding:18px 26px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:12px;flex-wrap:wrap}
  .logo{font-family:var(--mono);font-weight:700;font-size:20px}
  .logo .s{color:var(--accent)}
  .tag{color:var(--muted);font-size:13px;flex-basis:100%}
  main{max-width:1000px;margin:0 auto;padding:22px 26px 90px}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:18px}
  h2{font-size:13px;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);margin:0 0 12px}
  .row{display:flex;gap:18px;flex-wrap:wrap;align-items:flex-end}
  .fld{display:flex;flex-direction:column;gap:6px}
  .fld label{font-size:11px;text-transform:uppercase;letter-spacing:.5px;color:var(--muted)}
  select,input[type=text],input[type=number]{font-family:var(--sans);font-size:14px;border-radius:8px;border:1px solid var(--line);background:var(--panel2);color:var(--text);padding:9px 11px}
  input[type=text]{min-width:260px}
  button{font-family:var(--sans);font-size:14px;border-radius:8px;border:none;font-weight:650;cursor:pointer;padding:10px 20px}
  .primary{background:var(--accent);color:#04101f}
  .go{background:var(--accent2);color:#04160e}
  button:disabled{opacity:.5;cursor:default}
  .status{color:var(--muted);font-size:13px;margin-top:10px;font-family:var(--mono);min-height:18px}
  .loss{height:120px;display:flex;align-items:flex-end;gap:2px;margin-top:10px}
  .loss .bar{flex:1;background:var(--accent);border-radius:2px 2px 0 0;min-height:1px;opacity:.85}
  .out{font-family:var(--mono);font-size:14px;line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:14px;margin-top:10px}
  .out .prompt{color:var(--accent)}
  .muted{color:var(--muted);font-size:12px}
  .spinner{display:inline-block;width:13px;height:13px;border:2px solid var(--muted);border-top-color:var(--accent);border-radius:50%;animation:spin .7s linear infinite;vertical-align:middle;margin-right:6px}
  @keyframes spin{to{transform:rotate(360deg)}}
  .heads{display:flex;flex-direction:column;gap:16px}
  .headwrap{overflow-x:auto}
  .headwrap .desc{font-family:var(--mono);font-size:12px;color:var(--muted);margin-bottom:6px}
  svg{max-width:100%;height:auto}
  .pill{display:inline-block;font-size:11px;font-family:var(--mono);padding:2px 8px;border-radius:12px;background:rgba(94,155,255,.15);color:var(--accent);margin-left:6px}

  /* ---- Responsive: tablet and below ---- */
  @media (max-width:720px){
    header{padding:14px 16px}
    main{padding:18px 16px 80px}
    .row{gap:14px}
    /* each control takes a full row so nothing is cramped */
    .fld{flex-basis:100%}
    .fld input[type=number]{width:100% !important}
    input[type=text]{min-width:0;width:100%}
    select{width:100%}
    /* buttons go full-width with a taller tap target */
    .row button{width:100%;padding:13px}
    /* keep attention heatmaps legible: scroll horizontally instead of
       shrinking the cells into an unreadable blur */
    .headwrap{-webkit-overflow-scrolling:touch}
    .headwrap svg{max-width:none}
  }

  /* ---- Responsive: small phones ---- */
  @media (max-width:440px){
    main{padding:14px 12px 72px}
    .panel{padding:14px 13px}
    .logo{font-size:18px}
    .loss{height:90px}          /* shorter chart so it doesn't dominate */
    .out{font-size:13px;padding:12px}
  }

  /* respect reduced-motion preference: drop the spinner animation */
  @media (prefers-reduced-motion:reduce){ .spinner{animation:none} }
</style>
</head>
<body>
<header>
  <span class="logo"><span class="s">&#9633;</span> glassbox</span>
  <span class="tag">a transformer built from scratch in NumPy &#183; train, generate, and see inside</span>
</header>
<main>
  <div class="panel">
    <h2>1. Train a model</h2>
    <div class="row">
      <div class="fld">
        <label>Architecture</label>
        <select id="arch">
          <option value="gpt2">GPT-2 style (LayerNorm, learned pos, GELU)</option>
          <option value="llama">Llama style (RMSNorm, RoPE, SwiGLU, tied)</option>
        </select>
      </div>
      <div class="fld">
        <label>Layers</label>
        <select id="layers"><option>1</option><option selected>2</option><option>3</option></select>
      </div>
      <div class="fld">
        <label>Steps</label>
        <select id="steps"><option>100</option><option selected>200</option><option>300</option></select>
      </div>
      <button class="primary" id="trainBtn" onclick="startTrain()">Train</button>
    </div>
    <div class="status" id="trainStatus">Trains a small model on a Shakespeare snippet, live. A few seconds on a CPU.</div>
    <div class="loss" id="lossChart"></div>
  </div>

  <div class="panel" id="genPanel" style="opacity:.5;pointer-events:none">
    <h2>2. Generate <span id="genArch" class="pill" style="display:none"></span></h2>
    <div class="row">
      <div class="fld" style="flex:1">
        <label>Prompt</label>
        <input type="text" id="prompt" value="to be ">
      </div>
      <div class="fld">
        <label>Temperature</label>
        <input type="number" id="temp" value="0.8" step="0.1" min="0.1" max="2.0" style="width:90px">
      </div>
      <div class="fld">
        <label>New chars</label>
        <input type="number" id="nnew" value="120" step="10" min="10" max="400" style="width:90px">
      </div>
      <button class="go" id="genBtn" onclick="doGenerate()">Generate</button>
    </div>
    <div class="out" id="genOut"><span class="muted">Train a model first, then generate.</span></div>
    <div class="muted" style="margin-top:8px">Uses the KV-cache for fast generation (produces the same text as the slow path).</div>
  </div>

  <div class="panel" id="attnPanel" style="opacity:.5;pointer-events:none">
    <h2>3. See inside — attention</h2>
    <div class="row">
      <div class="fld" style="flex:1">
        <label>Text to inspect</label>
        <input type="text" id="attnText" value="to be or not to">
      </div>
      <button class="primary" id="attnBtn" onclick="doAttention()">Visualize attention</button>
    </div>
    <div class="muted" style="margin-top:8px">Rows = query position (the token looking), columns = key position (looked at), darker = more attention. Lower-triangular because attention is causal.</div>
    <div class="heads" id="heads"></div>
  </div>

  <footer class="muted" style="margin-top:30px">
    Everything here runs a transformer whose forward AND backward passes are
    hand-written in NumPy and gradient-checked. The Llama-style config adds
    RoPE, RMSNorm, SwiGLU and weight tying. This dashboard trains a tiny model
    for exploration; it is not a competitive language model.
  </footer>
</main>

<script>
let trained = false;

function startTrain(){
  const btn = document.getElementById('trainBtn');
  const arch = document.getElementById('arch').value;
  const layers = document.getElementById('layers').value;
  const steps = document.getElementById('steps').value;
  btn.disabled = true;
  const status = document.getElementById('trainStatus');
  status.innerHTML = '<span class="spinner"></span> starting...';
  const chart = document.getElementById('lossChart');
  chart.innerHTML = '';
  const losses = [];

  const params = new URLSearchParams({arch, layers, steps});
  const es = new EventSource('/train?' + params.toString());
  es.addEventListener('step', e => {
    const d = JSON.parse(e.data);
    losses.push(d.loss);
    status.innerHTML = '<span class="spinner"></span> step ' + d.step + '/' + d.total + ' · loss ' + d.loss.toFixed(3);
    drawLoss(losses);
  });
  es.addEventListener('done', e => {
    es.close();
    const d = JSON.parse(e.data);
    status.textContent = 'Trained ' + d.arch + ' model — loss ' + d.first.toFixed(2) + ' → ' + d.last.toFixed(3);
    trained = true;
    enable('genPanel'); enable('attnPanel');
    const pill = document.getElementById('genArch');
    pill.textContent = d.arch; pill.style.display = '';
    btn.disabled = false;
  });
  es.onerror = () => { es.close(); status.textContent = 'training error'; btn.disabled = false; };
}

function drawLoss(losses){
  const chart = document.getElementById('lossChart');
  const max = Math.max(...losses), min = Math.min(...losses);
  const span = (max - min) || 1;
  chart.innerHTML = '';
  // subsample to at most ~120 bars
  const stride = Math.max(1, Math.floor(losses.length / 120));
  for (let i = 0; i < losses.length; i += stride){
    const v = losses[i];
    const h = 6 + (1 - (v - min) / span) * 110;  // lower loss = taller (progress up)
    const bar = document.createElement('div');
    bar.className = 'bar';
    bar.style.height = h + 'px';
    bar.title = 'step ' + (i+1) + ': ' + v.toFixed(3);
    chart.appendChild(bar);
  }
}

async function doGenerate(){
  if (!trained) return;
  const btn = document.getElementById('genBtn');
  btn.disabled = true;
  const out = document.getElementById('genOut');
  out.innerHTML = '<span class="spinner"></span> generating...';
  const body = {
    prompt: document.getElementById('prompt').value,
    temperature: parseFloat(document.getElementById('temp').value),
    n_new: parseInt(document.getElementById('nnew').value, 10)
  };
  try{
    const r = await fetch('/generate', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
    const d = await r.json();
    if (d.error){ out.textContent = d.error; }
    else {
      out.innerHTML = '<span class="prompt">' + esc(d.prompt) + '</span>' + esc(d.text.slice(d.prompt.length));
    }
  } catch(e){ out.textContent = 'error: ' + e; }
  btn.disabled = false;
}

async function doAttention(){
  if (!trained) return;
  const btn = document.getElementById('attnBtn');
  btn.disabled = true;
  const heads = document.getElementById('heads');
  heads.innerHTML = '<span class="spinner"></span> computing attention...';
  try{
    const r = await fetch('/attention', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({text: document.getElementById('attnText').value})});
    const d = await r.json();
    if (d.error){ heads.textContent = d.error; btn.disabled = false; return; }
    heads.innerHTML = '';
    d.heads.forEach(h => {
      const wrap = document.createElement('div');
      wrap.className = 'headwrap';
      wrap.innerHTML = '<div class="desc">layer ' + h.layer + ' · head ' + h.head + ' — ' + esc(h.desc) + '</div>' + h.svg;
      heads.appendChild(wrap);
    });
  } catch(e){ heads.textContent = 'error: ' + e; }
  btn.disabled = false;
}

function enable(id){ const el = document.getElementById(id); el.style.opacity = '1'; el.style.pointerEvents = 'auto'; }
function esc(s){ return s==null?'':String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json_body(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            return json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {}

    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif parsed.path == "/train":
            self._train(parse_qs(parsed.query))
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path == "/generate":
            self._generate()
        elif self.path == "/attention":
            self._attention()
        else:
            self._send(404, "not found", "text/plain")

    def _event(self, name, data):
        try:
            self.wfile.write(f"event: {name}\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _train(self, q):
        arch = (q.get("arch", ["gpt2"])[0])
        if arch not in ("gpt2", "llama"):
            arch = "gpt2"
        layers = max(1, min(int(q.get("layers", ["2"])[0]), 4))
        steps = max(10, min(int(q.get("steps", ["200"])[0]), 500))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        # build dataset + model
        ds = CharDataset(SAMPLE_TEXT, block_size=32)
        model = GPT(vocab_size=ds.vocab_size, d_model=64, n_heads=4,
                    n_layers=layers, block_size=32, seed=0, arch=arch)

        # train inline, streaming each step's loss
        from .optimizer import Adam
        rng = np.random.default_rng(0)
        opt = Adam(lr=3e-3)
        losses = []
        for step in range(1, steps + 1):
            x, y = ds.get_batch(16, rng)
            _, loss = model.forward(x, y)
            model.backward()
            opt.step(model.params_and_grads())
            losses.append(float(loss))
            # stream every few steps to keep the socket lively without flooding
            if step == 1 or step % 3 == 0 or step == steps:
                self._event("step", {"step": step, "total": steps, "loss": float(loss)})

        with _LOCK:
            _STATE["model"] = model
            _STATE["dataset"] = ds
            _STATE["arch"] = arch

        self._event("done", {"arch": arch, "first": losses[0], "last": losses[-1]})

    def _generate(self):
        body = self._json_body()
        with _LOCK:
            model, ds = _STATE["model"], _STATE["dataset"]
        if model is None:
            self._send(200, json.dumps({"error": "train a model first"}), "application/json")
            return
        prompt = str(body.get("prompt", "the "))
        # only characters the model knows are valid
        prompt = "".join(c for c in prompt if c in ds.stoi) or ds.itos[0]
        temp = float(body.get("temperature", 0.8))
        temp = max(0.1, min(temp, 2.0))
        n_new = max(1, min(int(body.get("n_new", 120)), 400))
        text = generate_cached(model, ds, prompt, n_new, seed=0, temperature=temp)
        self._send(200, json.dumps({"prompt": prompt, "text": text}), "application/json")

    def _attention(self):
        body = self._json_body()
        with _LOCK:
            model, ds = _STATE["model"], _STATE["dataset"]
        if model is None:
            self._send(200, json.dumps({"error": "train a model first"}), "application/json")
            return
        text = str(body.get("text", "the "))
        text = "".join(c for c in text if c in ds.stoi)[:model.block_size] or ds.itos[0]
        idx = ds.encode(text)[None]
        model.forward(idx)
        maps = model.attention_maps()
        tokens = list(text)
        out = []
        for li, layer in enumerate(maps):
            for hi, head in enumerate(layer):
                desc = summarize_head(head[0])
                svg = attention_svg(head[0], tokens, title="")
                out.append({"layer": li, "head": hi, "desc": desc, "svg": svg})
        self._send(200, json.dumps({"heads": out}), "application/json")

    def log_message(self, *a):
        pass


def serve(port: int = 8000):
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    print(f"Glassbox dashboard at http://localhost:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
        server.shutdown()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Glassbox web dashboard")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    serve(args.port)
