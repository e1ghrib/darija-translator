#!/usr/bin/env python3
"""Gradio demo with a public gradio.live link (DARIJA_MT_SHARE=1), the same translator as app_api.py.

    DARIJA_MT_SHARE=1 python app_gradio.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import gradio as gr                                               # noqa: E402

from darija_mt.translator import DarijaTranslator                 # noqa: E402

EXAMPLES = ["واش عندك الوقت غدا؟", "wach bghiti tajine wla harira f lftour?", "had lmakla bnina bzaf, tbarkellah",
            "ma fhemtch chno bghiti tgol", "الحانوت ديال الدرب مسدود اليوم", "3afak fin kayn l7mam?"]


def main():
    tr = DarijaTranslator()

    def run(text):
        r = tr.translate(text)
        rows = [[n["darija"], n["kind"], n["en"], n["msa"], n["note"]] for n in r["notes"]]
        return r["darija_arabic"], r["en"], r["msa"], rows

    with gr.Blocks(title="Darija into English/Modern Standard Arabic") as demo:
        gr.Markdown(f"# Darija into English/Modern Standard Arabic\nMoroccan Darija in Arabic or Latin letters (Arabizi). "
                    f"Model: `{tr.label}`")
        inp = gr.Textbox(label="Darija", lines=3, value=EXAMPLES[0])
        btn = gr.Button("Translate", variant="primary")
        with gr.Row():
            en = gr.Textbox(label="English")
            msa = gr.Textbox(label="MSA (الفصحى)", rtl=True)
        src = gr.Textbox(label="Darija in Arabic script", rtl=True)
        notes = gr.Dataframe(headers=["word", "kind", "English", "MSA", "explanation"], label="Word notes",
                             wrap=True)
        gr.Examples(EXAMPLES, inputs=inp)
        btn.click(run, inp, [src, en, msa, notes])
        inp.submit(run, inp, [src, en, msa, notes])
    demo.queue().launch(server_name=os.environ.get("HOST", "0.0.0.0"), server_port=int(os.environ.get("PORT", 7860)),
                        share=os.environ.get("DARIJA_MT_SHARE", "0") == "1")


if __name__ == "__main__":
    main()
