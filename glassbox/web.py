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
    --bg:#ffffff; --sub:#f5f5f7; --inset:#fafafa;
    --ink:#1d1d1f; --ink2:#48484a; --muted:#86868b;
    --line:#d2d2d7; --line2:#e8e8ed;
    --accent:#0e7c86; --accent-press:#0a5f67; --accent-tint:rgba(14,124,134,.10);
    --good:#1a7f4b; --bad:#c0392b;
    --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace;
    --sans:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Helvetica Neue",Arial,sans-serif;
    --maxw:1000px;
  }
  *{box-sizing:border-box}
  html{-webkit-text-size-adjust:100%}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);
       font-size:17px;line-height:1.5;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}

  /* sticky, blurred nav */
  .nav{position:sticky;top:0;z-index:20;display:flex;align-items:center;gap:12px;
       padding:13px clamp(18px,5vw,40px);
       background:rgba(255,255,255,.72);backdrop-filter:saturate(180%) blur(20px);
       -webkit-backdrop-filter:saturate(180%) blur(20px);border-bottom:1px solid var(--line2)}
  .wordmark{display:flex;align-items:center;gap:9px;font-weight:600;font-size:19px;letter-spacing:-.012em}
  .wordmark .mark{color:var(--accent);display:inline-flex;align-items:center}
  .tagline{color:var(--muted);font-size:14px;margin-left:auto}

  main{max-width:var(--maxw);margin:0 auto;padding:0 clamp(18px,5vw,40px) 120px}

  /* hero: open with the thesis */
  .hero{padding:clamp(52px,9vw,100px) 0 clamp(24px,4vw,40px);max-width:760px}
  .eyebrow{font-size:14px;font-weight:600;color:var(--accent);margin:0 0 18px}
  .hero h1{font-size:clamp(2.4rem,6vw,3.9rem);line-height:1.05;letter-spacing:-.025em;font-weight:600;margin:0 0 22px}
  .lede{font-size:clamp(1.1rem,2.1vw,1.3rem);line-height:1.45;color:var(--ink2);margin:0;max-width:60ch;font-weight:400}

  /* panels */
  .panel{background:var(--sub);border-radius:20px;padding:clamp(20px,3vw,30px);margin-bottom:20px}
  .phead{display:flex;align-items:center;gap:12px;margin:0 0 20px;flex-wrap:wrap}
  .step{flex:none;width:26px;height:26px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;
        background:var(--accent-tint);color:var(--accent);font-size:13px;font-weight:600;font-family:var(--mono)}
  h2{font-size:19px;letter-spacing:-.014em;color:var(--ink);margin:0;font-weight:600}

  .row{display:flex;gap:clamp(16px,3vw,26px);flex-wrap:wrap;align-items:flex-end}
  .fld{display:flex;flex-direction:column;gap:8px;min-width:0}
  .fld label{font-size:12px;color:var(--muted);font-weight:600}
  select,input[type=text],input[type=number]{font-family:var(--sans);font-size:15px;border-radius:12px;
    border:1px solid var(--line);background:var(--bg);color:var(--ink);padding:10px 14px;transition:border-color .15s ease,box-shadow .15s ease}
  select{padding-right:36px;cursor:pointer;appearance:none;-webkit-appearance:none;
         background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='8'><path d='M1 1.5l5 5 5-5' stroke='%2386868b' stroke-width='1.6' fill='none' stroke-linecap='round' stroke-linejoin='round'/></svg>");
         background-repeat:no-repeat;background-position:right 13px center}
  input[type=text]{min-width:260px}
  select:hover,input:hover{border-color:var(--muted)}
  input:focus,select:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-tint)}

  button{font-family:var(--sans);font-size:16px;border:none;font-weight:500;cursor:pointer;
    padding:12px 26px;border-radius:980px;transition:background .15s ease,transform .06s ease}
  .primary,.go{background:var(--accent);color:#fff}
  .primary:hover,.go:hover{background:var(--accent-press)}
  button:active{transform:scale(.98)}
  button:disabled{opacity:.4;cursor:default}

  .status{color:var(--muted);font-size:14px;margin-top:16px;font-family:var(--mono);min-height:20px}

  /* loss chart: bars rise as loss falls */
  .loss{height:132px;display:flex;align-items:flex-end;gap:2px;margin-top:16px;
        background:var(--inset);border:1px solid var(--line2);border-radius:14px;padding:0 14px 8px}
  .loss .bar{flex:1;background:var(--accent);border-radius:3px 3px 0 0;min-height:1px}

  .out{font-family:var(--mono);font-size:14px;line-height:1.6;white-space:pre-wrap;word-break:break-word;
       background:var(--bg);border:1px solid var(--line2);border-radius:14px;padding:15px;margin-top:16px}
  .out .prompt{color:var(--accent)}
  .muted{color:var(--muted);font-size:13px}

  .spinner{display:inline-block;width:13px;height:13px;border:2px solid var(--line);border-top-color:var(--accent);
    border-radius:50%;animation:spin .7s linear infinite;vertical-align:middle;margin-right:6px}
  @keyframes spin{to{transform:rotate(360deg)}}

  .heads{display:flex;flex-direction:column;gap:16px;margin-top:16px}
  .headwrap{overflow-x:auto;-webkit-overflow-scrolling:touch}
  .headwrap .desc{font-family:var(--mono);font-size:12px;color:var(--muted);margin-bottom:8px}
  svg{max-width:100%;height:auto}
  .pill{display:inline-block;font-size:12px;font-family:var(--mono);padding:3px 10px;border-radius:980px;
    background:var(--accent-tint);color:var(--accent);margin-left:2px;vertical-align:middle}

  .hint{color:var(--muted);font-size:13px;margin-top:12px;line-height:1.5;max-width:72ch}

  footer{color:var(--muted);font-size:13px;margin-top:clamp(40px,7vw,64px);padding-top:26px;
    border-top:1px solid var(--line2);line-height:1.65;max-width:74ch}

  /* ---- Responsive: tablet and below ---- */
  @media (max-width:720px){
    .tagline{display:none}
    .fld{flex-basis:100%}
    .fld input[type=number]{width:100% !important}
    input[type=text]{min-width:0;width:100%}
    select{width:100%}
    .row button{width:100%}
    .headwrap svg{max-width:none}
  }

  /* ---- Responsive: small phones ---- */
  @media (max-width:440px){
    .out{font-size:13px;padding:12px}
  }

  /* respect reduced-motion preference */
  @media (prefers-reduced-motion:reduce){ .spinner{animation:none} button{transition:none} }
</style>
</head>
<body>
<nav class="nav">
  <span class="wordmark"><span class="mark"><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><rect x="2.4" y="2.4" width="11.2" height="11.2" rx="2.6"/><rect x="5.6" y="5.6" width="4.8" height="4.8" rx="1.2" opacity=".55"/></svg></span> glassbox</span>
  <span class="tagline">A transformer built from scratch in NumPy</span>
</nav>
<main>
  <section class="hero">
    <p class="eyebrow">Transformer internals, from scratch</p>
    <h1>See inside a transformer.</h1>
    <p class="lede">Glassbox is a working transformer whose forward and backward passes are hand-written in NumPy. Train a tiny model live, generate from it, then open up the attention it learned. Nothing is precomputed, and no GPU is needed.</p>
  </section>

  <div class="panel">
    <div class="phead"><span class="step">1</span><h2>Train a model</h2></div>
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
    <div class="phead"><span class="step">2</span><h2>Generate</h2><span id="genArch" class="pill" style="display:none"></span></div>
    <div class="row">
      <div class="fld" style="flex:1">
        <label>Prompt</label>
        <input type="text" id="prompt" value="to be ">
      </div>
      <div class="fld">
        <label>Temperature</label>
        <input type="number" id="temp" value="0.8" step="0.1" min="0.1" max="2.0" style="width:110px">
      </div>
      <div class="fld">
        <label>New chars</label>
        <input type="number" id="nnew" value="120" step="10" min="10" max="400" style="width:110px">
      </div>
      <button class="go" id="genBtn" onclick="doGenerate()">Generate</button>
    </div>
    <div class="out" id="genOut"><span class="muted">Train a model first, then generate.</span></div>
    <div class="hint">Uses the KV-cache for fast generation. It produces the same text as the slow path.</div>
  </div>

  <div class="panel" id="attnPanel" style="opacity:.5;pointer-events:none">
    <div class="phead"><span class="step">3</span><h2>See inside: attention</h2></div>
    <div class="row">
      <div class="fld" style="flex:1">
        <label>Text to inspect</label>
        <input type="text" id="attnText" value="to be or not to">
      </div>
      <button class="primary" id="attnBtn" onclick="doAttention()">Visualize attention</button>
    </div>
    <div class="hint">Rows are the query position (the token doing the looking), columns are the key position (the token looked at), darker means more attention. Every map is lower-triangular because attention is causal.</div>
    <div class="heads" id="heads"></div>
  </div>

  <footer>
    Every result here runs a transformer whose forward and backward passes are
    hand-written in NumPy and gradient-checked. The Llama-style config adds
    RoPE, RMSNorm, SwiGLU, and weight tying. This dashboard trains a tiny model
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
    status.textContent = 'Trained ' + d.arch + ' model, loss ' + d.first.toFixed(2) + ' → ' + d.last.toFixed(3);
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
      wrap.innerHTML = '<div class="desc">layer ' + h.layer + ' · head ' + h.head + ': ' + esc(h.desc) + '</div>' + h.svg;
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
