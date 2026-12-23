# Darija MT: Moroccan Darija → English / MSA (NLP Project 12)

ADLANI Mohamed · EL GHRIB Abdelmoumen · EL ANTIR Yassine · NLP 2025-2026

Translates Moroccan Darija written in Arabic letters (`واش عندك الوقت؟`) or Latin letters / Arabizi
(`wach 3ndek lw9t?`) into English and Modern Standard Arabic, and explains the words that have no direct
equivalent (tagine, hchouma, tbarkellah, l7anout...).

## Quick start on Vast.ai (copy and paste)

The same command installs the project the first time and updates it afterwards:

```bash
curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/vast.sh | bash
```

- **First time:** clones the code into `/workspace/nlp`, installs the packages, downloads the datasets, fine-tunes
  NLLB-200 1.3B, evaluates every system, then starts the demo and prints a public link (`https://xxxx.gradio.live`).
- **Next times:** pulls the changes from GitHub and restarts the demo with the model already trained (`outputs/` is
  never touched). Files edited on the instance are put in `git stash`, local commits in a backup branch.
- **While training is running:** nothing is changed, unless you ask with `RESTART=1`.

| Command (after the first run) | What it does |
|---|---|
| `bash /workspace/nlp/vast.sh` | update, then run |
| `bash /workspace/nlp/vast.sh update` | update the code only |
| `bash /workspace/nlp/vast.sh logs` | follow the run |
| `bash /workspace/nlp/vast.sh link` | show the public demo link |
| `bash /workspace/nlp/vast.sh stop` | stop training and demo |
| `RETRAIN=1 bash /workspace/nlp/vast.sh` | train again, for example after a change to the data or the model code |

Variants (put them before `bash`, for example `curl ... | PROFILE=quick bash`):

| Command | What changes | GPU / time (approx.) |
|---|---|---|
| `PROFILE=quick` | smoke test, tiny data | any GPU, ~5 min |
| `PROFILE=fast` | NLLB-200 distilled 600M, 400K examples, 2 epochs | 16 GB, ~1 h |
| *(default)* `PROFILE=standard` | NLLB-200 1.3B, 800K examples, 2 epochs | 24 GB, ~3-5 h |
| `PROFILE=best` | NLLB-200 3.3B, 1.2M examples, Adafactor + gradient checkpointing | 48-80 GB, ~8-12 h |
| `LLM=1` | also evaluates Atlas-Chat-9B (Darija LLM) as system E | +20 GB, +20 min |
| `SERVE=api` | FastAPI page + Cloudflare link instead of Gradio | |
| `SKIP_TRAIN=1` | only restart the demo with the model already trained | |
| `HF_TOKEN=hf_...` | adds the gated Terjman-v2 and Multilingual 22K training data, and evaluates on the gated FLORES+ and TerjamaBench test sets | |

The columns of the gated datasets are not documented, so `data.py` recognises them by name: check the
`terjman_v2 columns:` line in `run.log`. A dataset that cannot be read is skipped with a warning.
Times are estimates for an A100/RTX 4090 class GPU. Give the instance at least 80 GB of disk (100 GB for `best`).

## Hugging Face token (optional)

The project runs without a token: the main corpora are in this repository. A token adds the protected corpora
(Terjman-v2 and Multilingual 22K for training, FLORES+ and TerjamaBench for evaluation).

**Never put the token in a file of this repository, in a commit or in a chat.** Type it only in the Vast.ai terminal.

1. Create a token of type **Read** on <https://huggingface.co/settings/tokens>.
2. With the same account, open each page and accept its conditions (once):
   - training: [Terjman-v2 580K](https://huggingface.co/datasets/BounharAbdelaziz/Terjman-v2-English-Darija-Dataset-580K),
     [Terjman-v2 350K](https://huggingface.co/datasets/BounharAbdelaziz/Terjman-v2-English-Morocco-Darija-Dataset-350K),
     [Multilingual 22K](https://huggingface.co/datasets/BounharAbdelaziz/Morocco-Darija-Translation-Dataset-Multilingual-22K),
     [atlasia synthetic](https://huggingface.co/datasets/atlasia/Synthetic-Data-English-Darija) (small);
   - evaluation: [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus),
     [TerjamaBench](https://huggingface.co/datasets/atlasia/TerjamaBench).
3. In the Vast.ai terminal, run this line **alone**, exactly as written. Press Enter, paste the token, press Enter again.
   Nothing is displayed, which is normal:
   ```bash
   read -rs HF_TOKEN
   ```
   `read` waits for the text, `-s` hides it, `-r` keeps it exactly as pasted. The token is not saved in the history.
4. Pass it to the programs started from this terminal, and check it without displaying it:
   ```bash
   export HF_TOKEN
   [ -n "$HF_TOKEN" ] && echo "Token OK" || echo "Token empty"
   ```
5. Start the project in the same terminal:
   ```bash
   curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/vast.sh | PROFILE=quick bash   # short test
   curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/vast.sh | bash                 # full training
   ```
   The short test uses the token only for the evaluation sets; the protected training corpora are loaded by the full
   training. If a model is already trained, add `RETRAIN=1` before `bash` to train again with them.

The token is forgotten when the terminal is closed: repeat steps 3 to 5 in a new one. A run that has already started
keeps it.

## What changed from v1, and why

| Problem in v1 | v2 |
|---|---|
| Trained on 8K DODa-10K sentences only | up to 400K–1.2M cleaned pairs depending on the profile, from the open sources listed below, with test-set leakage removed |
| NLLB 600M | NLLB-200 1.3B by default (3.3B with `PROFILE=best`); same base as Terjman-Ultra, the best open Darija NLLB model |
| Latin-script input went through a rule-based transliterator first | the model is trained directly on both scripts, so Arabizi errors no longer cascade |
| Words with no English / Arabic equivalent were dropped or copied as is | cultural glossary + 62K-word DODa lexicon: taught to the model in training, words left untranslated are repaired, and the app shows a "word notes" table with explanations |
| Gradio only | Gradio share link, or a FastAPI page + free Cloudflare tunnel when gradio.live is unavailable |

## Data

The first six rows of the table are stored in [`data/corpora/`](data/corpora/README.md) (40 MB), so training works
without downloading any dataset from Hugging Face (`DMT_DATA=hub` downloads the originals instead). The others are
downloaded when reachable, otherwise skipped. The **NLLB model** still comes from Hugging Face on the first run (2.5 GB
for 600M, 5.5 GB for 1.3B: too large for GitHub) and is then kept in `/workspace/hf_cache`.

M-A-D/DarijaBridge was removed: its rows are FLORES sentences, most without a translation, and FLORES+ is a test set.

| Source | Size used | Licence | Role |
|---|---|---|---|
| [MBZUAI-Paris/DODa-10K](https://huggingface.co/datasets/MBZUAI-Paris/DODa-10K) | 10K, both scripts + EN + MSA | CC BY-NC 4.0 | gold: 80/10/10 split (seed 42); the test split is the main benchmark |
| [DODa GitHub](https://github.com/darija-open-dataset/dataset) sentences | 49K human sentences, both scripts + EN | CC BY-NC 4.0 | training |
| DODa lexicon (same repo) | 62K words, up to 6 spellings each | CC BY-NC 4.0 | glossary, transliteration, word-level training pairs |
| DODa-500K synthetic (same repo) | `doda_grounded` rows only, capped | CC BY-NC 4.0 | training (`--no-synthetic` to leave out) |
| [ilias-brh arabizi pairs](https://huggingface.co/datasets/ilias-brh/english-darija-arabizi-sentence-pairs) | 256K Latin-script rows after cleaning, capped | CC BY-NC-SA 4.0 | training |
| [atlasia/darija_english](https://huggingface.co/datasets/atlasia/darija_english) | comments, stories, web, doda | CC BY-NC 4.0 | training |
| [atlasia/darija-english-combined](https://huggingface.co/datasets/atlasia/darija-english-combined) | 1.04M rows, public, includes Terjman-v2 580K; capped by profile together with the row below | see card | training |
| [Terjman-v2 580K](https://huggingface.co/datasets/BounharAbdelaziz/Terjman-v2-English-Darija-Dataset-580K) and [350K](https://huggingface.co/datasets/BounharAbdelaziz/Terjman-v2-English-Morocco-Darija-Dataset-350K) | 579K + 355K rows, de-duplicated and capped by profile | not stated on the cards | training; **gated**: accept the conditions on each page, then set `HF_TOKEN` |
| [Darija Multilingual 22K](https://huggingface.co/datasets/BounharAbdelaziz/Morocco-Darija-Translation-Dataset-Multilingual-22K) | ~22K | not stated on the card | training; **gated**, same steps |
| [arabml](https://huggingface.co/datasets/AbderrahmanSkiredj1/arabml_darija_english_parallel_dataset) + [atlasia synthetic](https://huggingface.co/datasets/atlasia/Synthetic-Data-English-Darija) | <10K + 1K | not stated on the cards | training |
| MADAR-26 (Rabat, Fes) | ~12K with MSA | on request from CAMeL Lab | optional: `MADAR_DIR=/path bash vast.sh` |
| PADIC | Moroccan dialects ↔ MSA | research licence | not downloadable automatically; can be added like MADAR |
| [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) devtest `ary_Arab` | 1,012 | CC BY-SA 4.0, gated | test only (needs `HF_TOKEN`) |
| [atlasia/TerjamaBench](https://huggingface.co/datasets/atlasia/TerjamaBench) | 850 culture-rich sentences | gated | test only (needs `HF_TOKEN`) |
| `data/cultural_glossary.csv` | 76 hand-written entries | ours | glossary for words with no direct equivalent |

Cleaning: wrong-script cells removed, length and length-ratio filters, duplicates removed, and any training row whose
Darija (either script) or English sentence appears in a test set is dropped (DODa-10K was built from DODa, so this matters).
MSA examples are upsampled to 30% of training, because MSA references are much rarer than English ones.

## Systems compared

| | System | Course chapter |
|---|---|---|
| A | TF-IDF character n-gram translation memory | Ch. 4 |
| B | Seq2Seq: BiGRU encoder + additive attention + GRU decoder, from scratch | Ch. 7 |
| C | NLLB-200 zero-shot (`ary_Arab` → `eng_Latn` / `arb_Arab`) | Ch. 0, 7 |
| D | NLLB-200 fine-tuned on the combined corpus (one model, both directions, both scripts) | Ch. 0 |
| D+ | D + glossary repair of untranslated words: **the model the app uses** | Ch. 3, 5 |
| F | Combination: translation memory when a near-identical sentence exists (cosine ≥ 0.95), otherwise a chrF++ vote (MBR-style) between 5 candidates of D and C, then glossary repair (`darija_mt/combine.py`) | Ch. 4, 7 |
| E | Atlas-Chat-9B prompted with examples and glossary hints (optional `LLM=1`) | Ch. 0, 7 |

Metrics: chrF++ (main) and BLEU with sacreBLEU, per test set, input script (arabic / latin) and target (en / msa);
MSA is normalized (alef / ya / ta marbuta) before scoring. Outputs: `outputs/results.csv`, `outputs/results.md`,
`outputs/results.png`, `outputs/leaderboard.json`, and every prediction in `outputs/predictions/`.

### First measurements (CPU, before any fine-tuning)

chrF++ / BLEU on the same 300 random sentences of the DODa-10K test split:

| System | arabic → en | latin → en | arabic → msa | latin → msa |
|---|---|---|---|---|
| A, TF-IDF memory (DODa sentences only) | 22.0 / 8.9 | 20.5 / 7.6 | 20.7 / 5.4 | 18.4 / 4.2 |
| C, NLLB-200 distilled 600M, zero-shot | 35.0 / 15.8 | 38.6 / 19.9 | 31.6 / 7.9 | 33.8 / 8.7 |

Systems B, D and F are filled in by the full run on a GPU, on the whole test split (993 sentences).

### Published reference points (to compare your numbers with)

| System | Test | chrF | BLEU | Source |
|---|---|---|---|---|
| Atlas-Chat-9B | DODa-10K translation (all directions) | 50.4 | 28.0 | [Atlas-Chat paper, Table 2](https://arxiv.org/abs/2409.17912) |
| Atlas-Chat-27B | same | 51.7 | 29.6 | same |
| Best AMIYA 2026 system, Darija → English | FLORES/MADAR (chrF++) | 51.0 | | [VarDial 2026 AMIYA overview](https://aclanthology.org/2026.vardial-1.1.pdf) |
| Best AMIYA 2026 system, Darija → MSA | same (chrF++) | 44.1 | | same |
| Terjman-Ultra v2.0 (NLLB 1.3B fine-tuned), English → Darija | TerjamaBench | 44.7 | 25.0 | [model card](https://huggingface.co/atlasia/Terjman-Ultra-v2.0) |

These are on different test sets and directions, so treat them as orders of magnitude, not a leaderboard.

## Files

| File | What it is |
|---|---|
| `vast.sh` | the one command: download or update the code, then run |
| `run_vast.sh` | install, pipeline, demo (started by `vast.sh`) |
| `pipeline.py` | `prepare`, `train`, `evaluate`, or `all`; `--help` for options |
| `darija_mt/data.py` | dataset loaders, cleaning, leakage filter, split |
| `darija_mt/text.py` | normalization, script detection, Arabizi → Arabic transliteration |
| `darija_mt/glossary.py` | cultural glossary + DODa lexicon: training pairs, word notes, repair |
| `darija_mt/nllb.py` | NLLB fine-tuning and translation |
| `darija_mt/baselines.py` | systems A and B |
| `darija_mt/llm.py` | system E (Atlas-Chat) |
| `darija_mt/combine.py` | system F (memory + vote + glossary) |
| `darija_mt/evaluate.py` | chrF++ / BLEU, result tables and plot |
| `darija_mt/translator.py` | the translator used by both apps |
| `app_gradio.py`, `app_api.py` + `static/index.html` | the two demos |
| `scripts/export_corpora.py` | rebuilds `data/corpora/` from the original sources |
| `scripts/serve.sh` | start a demo with a public link (`gradio` or `api`) |
| `notebooks/DarijaMT.ipynb` | the pipeline step by step, with tables and error analysis, for the presentation |
| `tests/test_core.py` | unit tests: `python -m pytest -q` |

## Demo

```bash
bash scripts/serve.sh gradio   # https://xxxx.gradio.live (falls back to api automatically if the share link fails)
bash scripts/serve.sh api      # FastAPI on port 8000 + https://xxxx.trycloudflare.com
```

API: `curl -X POST localhost:8000/api/translate -H 'Content-Type: application/json' -d '{"text":"wach 3ndek lw9t?"}'`
returns `en`, `msa`, `darija_arabic` and `notes` (words with no direct equivalent, expressions, unknown words).

The demo runs only while the Vast instance runs. To keep the model and start it again elsewhere, see the next section.

| Variable | Default | Meaning |
|---|---|---|
| `DARIJA_MT_MODEL` | `outputs/nllb_finetuned`, else base NLLB 600M | local folder or Hub repo |
| `DARIJA_MT_ENGINE` | `nllb` | `llm` to serve Atlas-Chat instead (`DARIJA_MT_LLM` picks the model) |
| `DARIJA_MT_BEAMS` | 5 | beam size |
| `HF_TOKEN` | none | gated datasets / private model |
| `HOST`, `PORT` | 0.0.0.0, 7860 (Gradio) / 8000 (API) | |

## Save the model to Hugging Face and redeploy it

Do this after training and **before destroying the Vast.ai instance**: destroying it deletes the model. (A *stopped*
instance keeps its files, but Vast.ai still charges for the disk.) If your folder is `~/nlp`, use it instead of
`/workspace/nlp`.

### 1. Check that training and evaluation are finished

```bash
cd /workspace/nlp
cat outputs/trained_profile outputs/results.md
```

It prints the profile (`standard`, `fast` or `best`), then the scores. `quick` is only the test model. "No such file"
means that the run is not finished: follow it with `bash vast.sh logs`.

### 2. Push the model to Hugging Face

Create a token of type **Write** on <https://huggingface.co/settings/tokens>. Replace `YOUR_NAME` with your Hugging Face
user name; the first command asks for the token.

```bash
hf auth login
hf upload YOUR_NAME/darija-nllb outputs . --private --exclude "data/*" --exclude "cache/*" --exclude "checkpoints/*"
```

This creates a private repository with the model, the glossary, the transliteration table, the predictions and the scores.
The training data is left out: it can contain protected corpora, and the script rebuilds it when needed. Before
destroying the instance, open `https://huggingface.co/YOUR_NAME/darija-nllb/tree/main` and check that it shows
`trained_profile`, `results.md` and `nllb_finetuned/model.safetensors`.

### 3. Redeploy on a new GPU server

A **Read** token is enough here.

```bash
curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/vast.sh | bash -s update   # code only
cd /workspace/nlp
pip install -q -r requirements.txt
hf auth login
hf download YOUR_NAME/darija-nllb --local-dir outputs
bash vast.sh
```

`vast.sh` finds the trained model, prints `already trained: kept`, skips training and starts the demo. Show the public link
with `bash vast.sh link`. Do not set `PROFILE` or `RETRAIN=1` here, they can start a new training.

Without a GPU, replace the last line by `python app_api.py` and open port 8000 (`DARIJA_MT_BEAMS=1` makes it faster).

### 4. Push a newer model

After another training, run step 2 again: the new files replace the old ones, and the older version stays in the history
of the Hugging Face repository.

## Licence

DODa, DODa-10K, atlasia data and NLLB-200 are CC BY-NC 4.0: study and demos, not commercial use.
