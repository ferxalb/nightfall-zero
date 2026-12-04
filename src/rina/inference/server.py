# ruff: noqa: E501
"""Local web UI for RiNA (standard library only). Binds to 127.0.0.1 ONLY: no public endpoint (CLAUDE.md).

GET  /             the page
GET  /api/info     checkpoint identity
POST /api/generate {"prompt", ...GenerationConfig}  -> NDJSON stream of token events, then a final {"done": true, ...}
POST /api/score    {"text"}                         -> bits/byte and per-token NLL
POST /api/top      {"prompt", "k"}                  -> next-token distribution
POST /api/route    {"prompt"}                       -> expert load per loop
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rina.inference.runtime import Rina, config_from_dict

LOCALHOST = "127.0.0.1"
MAX_BODY = 64 * 1024
MAX_NEW_TOKENS = 1024


def make_handler(rina: Rina):
    lock = threading.Lock()  # one model, one request at a time

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            return

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            if n > MAX_BODY:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):  # noqa: N802
            if self.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/info":
                self._json(200, rina.describe())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            try:
                req = self._body()
                if self.path == "/api/generate":
                    cfg = config_from_dict(req)
                    if cfg.max_new_tokens > MAX_NEW_TOKENS:
                        raise ValueError(f"max_new_tokens <= {MAX_NEW_TOKENS}")
                    with lock:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/x-ndjson")
                        self.end_headers()
                        for ev in rina.stream(str(req.get("prompt", "")), cfg):
                            self.wfile.write((json.dumps(ev) + "\n").encode())
                            self.wfile.flush()
                    self.close_connection = True
                    return
                with lock:
                    if self.path == "/api/score":
                        self._json(200, rina.score(str(req.get("text", ""))))
                    elif self.path == "/api/top":
                        self._json(200, rina.top_next(str(req.get("prompt", "")), int(req.get("k", 10))))
                    elif self.path == "/api/route":
                        self._json(200, rina.routing(str(req.get("prompt", ""))))
                    else:
                        self._json(404, {"error": "not found"})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                self._json(400, {"error": str(e)})

    return Handler


def make_server(rina: Rina, port: int = 8765, host: str = LOCALHOST) -> ThreadingHTTPServer:
    if host != LOCALHOST:
        raise PermissionError("RiNA's UI binds to 127.0.0.1 only (no public endpoints)")
    return ThreadingHTTPServer((host, port), make_handler(rina))


def serve(rina: Rina, port: int = 8765) -> None:
    srv = make_server(rina, port)
    print(f"RiNA UI on http://{LOCALHOST}:{srv.server_address[1]}  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>RiNA Genesis</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--line:#e7e5e4;--acc:#4338ca;--gen:#eef2ff}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--line:#44403c;--acc:#a5b4fc;--gen:#312e81}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:980px;margin:0 auto;padding:24px}h1{font-size:20px;margin:0 0 4px}.mut{color:var(--mut);font-size:13px}
textarea{width:100%;min-height:110px;font:14px/1.5 ui-monospace,monospace;padding:10px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--fg)}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:10px 0}label{font-size:13px;color:var(--mut)}
input[type=number]{width:80px;padding:4px;border:1px solid var(--line);border-radius:6px;background:transparent;color:var(--fg)}
button{padding:7px 14px;border:0;border-radius:8px;background:var(--acc);color:var(--bg);font-weight:600;cursor:pointer}
button.sec{background:transparent;color:var(--acc);border:1px solid var(--acc)}
#out{white-space:pre-wrap;font:14px/1.55 ui-monospace,monospace;border:1px solid var(--line);border-radius:8px;padding:12px;min-height:120px}
#out .g{background:var(--gen)}table{border-collapse:collapse;font:13px ui-monospace,monospace}td{padding:2px 10px 2px 0}
</style></head><body><main>
<h1>RiNA Genesis</h1><div class="mut" id="info">loading…</div>
<p class="mut">Base language model: it <b>continues</b> text; it does not follow instructions. Highlighted text is generated.</p>
<textarea id="prompt">It was a cold morning in the village, and</textarea>
<div class="row">
<label>temperature <input type="number" id="temperature" value="0.8" step="0.1" min="0"></label>
<label>top-p <input type="number" id="top_p" value="0.95" step="0.05" min="0.05" max="1"></label>
<label>top-k <input type="number" id="top_k" value="0" min="0"></label>
<label>rep. penalty <input type="number" id="repetition_penalty" value="1.0" step="0.05" min="1"></label>
<label>tokens <input type="number" id="max_new_tokens" value="160" min="1" max="1024"></label>
<label>seed <input type="number" id="seed" value="0"></label></div>
<div class="row"><button id="go">Generate</button><button class="sec" id="score">Score prompt</button>
<button class="sec" id="top">Next-token distribution</button><span class="mut" id="stat"></span></div>
<div id="out"></div><div id="side" style="margin-top:12px"></div>
</main><script>
const $=id=>document.getElementById(id);
fetch('/api/info').then(r=>r.json()).then(i=>{$('info').textContent=`${i.checkpoint} · step ${i.step} · ${i.parameters.toLocaleString()} parameters · sha256 ${i.sha256.slice(0,12)}…`});
function cfg(){const c={};for(const k of ['temperature','top_p','top_k','repetition_penalty','max_new_tokens','seed'])c[k]=Number($(k).value);return c}
async function post(p,b){const r=await fetch(p,{method:'POST',body:JSON.stringify(b)});return r}
$('go').onclick=async()=>{const prompt=$('prompt').value;$('out').textContent='';const pre=document.createTextNode(prompt);const g=document.createElement('span');g.className='g';$('out').append(pre,g);
 const t0=performance.now();let n=0;const r=await post('/api/generate',{prompt,...cfg()});if(!r.ok){$('stat').textContent=(await r.json()).error;return}
 const rd=r.body.getReader();const dec=new TextDecoder();let buf='';
 for(;;){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let i;
  while((i=buf.indexOf('\n'))>=0){const ev=JSON.parse(buf.slice(0,i));buf=buf.slice(i+1);
   if(ev.done){$('stat').textContent=`${ev.new_tokens} tokens · ${(ev.new_tokens/((performance.now()-t0)/1000)).toFixed(0)} tok/s · mean log p ${ev.mean_logp.toFixed(2)} · ${ev.stop_reason}`}
   else{g.textContent+=ev.text;n++}}}};
$('score').onclick=async()=>{const r=await (await post('/api/score',{text:$('prompt').value})).json();if(r.error){$('stat').textContent=r.error;return}
 const w=[...r.per_token].sort((a,b)=>b.nll-a.nll).slice(0,12);$('side').innerHTML=`<b>${r.bits_per_byte.toFixed(3)} bits/byte</b> · CE ${r.ce.toFixed(3)} · ${r.tokens} tokens<br><span class="mut">hardest tokens</span><table>${w.map(x=>`<tr><td>${JSON.stringify(x.piece)}</td><td>${x.nll.toFixed(2)}</td></tr>`).join('')}</table>`};
$('top').onclick=async()=>{const r=await (await post('/api/top',{prompt:$('prompt').value,k:15})).json();if(r.error){$('stat').textContent=r.error;return}
 $('side').innerHTML=`<span class="mut">next token</span><table>${r.map(x=>`<tr><td>${(x.p*100).toFixed(1)}%</td><td>${JSON.stringify(x.piece)}</td></tr>`).join('')}</table>`};
</script></body></html>
"""
