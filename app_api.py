#!/usr/bin/env python3
"""FastAPI demo: a single web page + a JSON API. Works anywhere (Vast.ai port, cloudflared tunnel, laptop).

    python app_api.py                      # http://0.0.0.0:8000
    DARIJA_MT_ENGINE=llm python app_api.py # use Atlas-Chat instead of the fine-tuned NLLB

API:  POST /api/translate {"text": "wach 3ndek lw9t?"}  ->  {"en": ..., "msa": ..., "darija_arabic": ..., "notes": [...]}
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException                         # noqa: E402
from fastapi.responses import FileResponse                        # noqa: E402
from pydantic import BaseModel                                    # noqa: E402

app = FastAPI(title="Darija into English/Modern Standard Arabic translator")
_tr, _lock = None, threading.RLock()


def translator():
    global _tr
    with _lock:
        if _tr is None:
            from darija_mt.translator import DarijaTranslator
            _tr = DarijaTranslator()
            print("[app] model ready:", _tr.label, flush=True)
    return _tr


class Req(BaseModel):
    text: str
    targets: list[str] = ["en", "msa"]


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "model": _tr.label if _tr else "loading on first request"}


@app.post("/api/translate")
def translate(req: Req):
    if len(req.text) > 2000:
        raise HTTPException(413, "text too long (2000 characters max)")
    targets = [t for t in req.targets if t in ("en", "msa")] or ["en", "msa"]
    with _lock:
        return translator().translate(req.text, targets)


if __name__ == "__main__":
    import uvicorn
    if os.environ.get("DARIJA_MT_PRELOAD", "1") == "1":
        translator()
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", 8000)))
