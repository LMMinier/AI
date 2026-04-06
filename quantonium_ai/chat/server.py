import sys
from unittest.mock import MagicMock

# Stub PyQt5 before inference.py tries to import it (headless server)
sys.modules['PyQt5'] = MagicMock()
sys.modules['PyQt5.QtCore'] = MagicMock()
sys.modules['PyQt5.QtWidgets'] = MagicMock()
sys.modules['PyQt5.QtGui'] = MagicMock()

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("QUANTONIUM_RFT_FILE_MODE", "0")
os.environ.setdefault("QUANTONIUM_RFTMW_MAX_NEW_TOKENS", "512")
os.environ.setdefault("QUANTONIUM_RFTMW_TEMPERATURE", "0.7")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from quantonium_ai.chat.inference import build_reply

app = FastAPI(title="Quantonium AI - RFTMW Engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class FakeCtx:
    _local_llm_enabled = True
    _quantum_ai_enabled = False
    _agent_mode = False
    _local_backend = "rftmw"
    _torch_ok = True
    _router = None
    _rftmw_model_id = "ai/models/huggingface/Qwen2.5-1.5B-Instruct"
    _enhanced_patterns = {}
    _conversation_examples = []


ctx = FakeCtx()


class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
async def chat(req: ChatRequest):
    result = build_reply(ctx, req.message)
    return {"reply": result["reply"], "confidence": result.get("confidence", 0)}


@app.get("/health")
async def health():
    return {"status": "ok", "backend": "rftmw"}


@app.get("/", response_class=HTMLResponse)
async def ui():
    return """<!DOCTYPE html>
<html>
<head>
  <title>Quantonium AI</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: monospace; background: #0a0a0a; color: #00ff88;
           display: flex; flex-direction: column; height: 100vh; }
    h2 { padding: 16px; border-bottom: 1px solid #00ff8844; font-size: 16px; }
    #log { flex: 1; overflow-y: auto; padding: 16px; display: flex;
           flex-direction: column; gap: 12px; }
    .bubble { padding: 10px 14px; border-radius: 8px; max-width: 80%;
              white-space: pre-wrap; line-height: 1.5; }
    .user { background: #1a1a3a; color: #88aaff; align-self: flex-end; }
    .ai   { background: #001a0f; color: #00ff88; align-self: flex-start; border: 1px solid #00ff8844; }
    .thinking { color: #666; font-style: italic; align-self: flex-start; }
    #bar  { display: flex; padding: 12px; border-top: 1px solid #00ff8844; gap: 8px; }
    #msg  { flex: 1; background: #111; color: #00ff88; border: 1px solid #00ff8844;
            padding: 10px; font-size: 14px; font-family: monospace; border-radius: 4px; }
    #msg:focus { outline: none; border-color: #00ff88; }
    button { background: #00ff88; color: #000; padding: 10px 20px; border: none;
             cursor: pointer; font-weight: bold; border-radius: 4px; font-family: monospace; }
    button:hover { background: #00cc66; }
  </style>
</head>
<body>
  <h2>&#9883; Quantonium AI &mdash; RFTMW Engine</h2>
  <div id="log"></div>
  <div id="bar">
    <input id="msg" placeholder="Ask anything..." autofocus
           onkeydown="if(event.key==='Enter' && !event.shiftKey){event.preventDefault();send()}" />
    <button onclick="send()">Send</button>
  </div>
  <script>
    const log = document.getElementById('log');
    function append(cls, text) {
      const d = document.createElement('div');
      d.className = 'bubble ' + cls;
      d.textContent = text;
      log.appendChild(d);
      log.scrollTop = log.scrollHeight;
      return d;
    }
    async function send() {
      const inp = document.getElementById('msg');
      const msg = inp.value.trim();
      if (!msg) return;
      inp.value = '';
      append('user', msg);
      const thinking = append('thinking', 'Thinking...');
      try {
        const r = await fetch('/chat', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({message: msg})
        });
        const d = await r.json();
        thinking.remove();
        append('ai', d.reply);
      } catch(e) {
        thinking.textContent = 'Error: ' + e.message;
        thinking.className = 'bubble ai';
      }
    }
  </script>
</body>
</html>"""
