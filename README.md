# Darija MT: Moroccan Darija into English/Modern Standard Arabic (NLP Project 12)

ADLANI Mohamed · EL GHRIB Abdelmoumen · EL ANTIR Yassine · NLP 2025-2026

Translates Moroccan Darija written in Arabic letters (`واش عندك الوقت؟`) or Latin letters / Arabizi
(`wach 3ndek lw9t?`) into English and Modern Standard Arabic, and explains the words that have no direct
equivalent (tagine, hchouma, tbarkellah, l7anout...).

## Interactive menu

One command, with nothing to remember:

```bash
bash menu.sh
```

On a new machine, get the project first: `git clone https://github.com/e1ghrib/nlp.git /workspace/nlp && cd /workspace/nlp`.

The menu asks questions, shows a summary with the equivalent command, and starts nothing long, public or hard to undo
without a confirmation. It calls the scripts of the next section, which keep working on their own. Enter accepts the
answer in brackets, `0` goes back, and a run continues in the background if you close the menu or the terminal.

| Option | What you can do there |
|---|---|
| 1. Train Model | choose the profile (quick, fast, standard, best), then retrain, upload, gated datasets, Atlas-Chat-9B, datasets |
| 2. Deploy on Google Colab | link of the notebook and the steps to follow; the demo runs on Colab, not on this machine |
| 3. Upload Trained Model | send the model of this machine to Hugging Face as the next version |
| 4. Evaluate Models | systems A, B, C, D, D+, F, with or without E, or only some; leaderboard, Arabic / Latin script and English / MSA comparisons, plots, CSV files |
| 5. Model Configuration | default profile, demo interface, engine and beam size; the model on this machine |
| 6. Dataset Configuration | local copies or Hugging Face originals, gated datasets, MADAR, synthetic data; prepare and clean now |
| 7. Hugging Face Configuration | token, authentication check, destination repository, upload, versions, deployment |
| 8. Demo Management | demo of the model on this machine (the one `train.sh` starts): start, status, public link, stop, log |
| 9. GitHub Repository Management | status, pull, modifications, backup, commit, push, history, branches, remote status, stash |
| 10. Logs and Results | follow the run, errors, demo logs, scores, GPU and disk |
| 11. Update Project | install the changes of GitHub, and the Python packages if you want |

**Examples**

- *Train and upload:* `1`, then `3` (standard), answer the questions, paste the token when asked, check the summary, `y`.
- *Deploy version 2:* `2` shows the link of the Colab notebook; write `v2` in `VERSION` (step 3), then *Run all*.
- *Score only the fine-tuned model again:* `4`, `3`, `D D+`, `y`. Then `4` shows the leaderboard.
- *Save your work on GitHub:* `9`, `3` to look at the changes, `5` to commit, `6` to push.

**Models and versions.** Before a new training replaces a model, the menu proposes to keep it in `outputs-<date>/`.
Uploaded versions are never replaced: each upload is a new one (see "Model versions on Hugging Face").

**Hugging Face token.** It is typed without being displayed, kept in memory until the menu closes, and given only to the
commands that need it. The other choices are saved in `.menu.conf`, which git ignores.

**GitHub.** The menu never force-pushes and never overwrites a modified file: when the same file changed here and on GitHub,
it asks before putting your version aside with `git stash`. It refuses to commit or push access tokens, model files,
`outputs/`, files over 50 MB, and datasets outside `data/corpora/`. Unlike `bash train.sh`, which installs the `main`
branch before each run, the menu always runs the code that is in the folder; updating is a separate choice (11).

**Scripts without a terminal** can use `bash menu.sh status` and `bash menu.sh results`, and the commands below to train or upload.

## Quick start on Vast.ai (copy and paste)

| File | What it does |
|---|---|
| `train.sh` | trains the model, evaluates it, uploads it to Hugging Face, starts the demo |
| `upload.sh` | uploads the model already trained on this machine (only needed if the upload of `train.sh` failed) |

Each one installs the project the first time and updates the code afterwards. To train:

```bash
curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/train.sh | bash
```

- **First time:** clones the code into `/workspace/nlp`, asks for your Hugging Face token (type **Write**, see below),
  installs the packages, fine-tunes NLLB-200 1.3B, evaluates every system, uploads the model to
  [elghrib/darija](https://huggingface.co/elghrib/darija) as `v1`, then starts the demo and prints a public link
  (`https://xxxx.gradio.live`). The next training is uploaded as `v2`, and so on.
- **Next times:** pulls the changes from GitHub and restarts the demo with the model already trained (`outputs/` is
  never touched). Files edited on the instance are put in `git stash`, local commits in a backup branch.
- **While training is running:** nothing is changed, unless you ask with `RESTART=1`.

| Command (after the first run, in `/workspace/nlp`) | What it does |
|---|---|
| `bash train.sh` | update the code, then run; a model already trained is kept |
| `RETRAIN=1 bash train.sh` | train again, for example after a change to the data or the model code |
| `bash upload.sh` | upload the model already trained, without training again |
| `bash train.sh logs` | follow the run |
| `bash train.sh link` | show the public demo link |
| `bash train.sh stop` | stop training and demo |
| `bash train.sh update` | update the code only |

Variants (put them before `bash`, for example `curl ... | PROFILE=quick bash`):

| Command | What changes | GPU / time (approx.) |
|---|---|---|
| `PROFILE=quick` | smoke test, tiny data | any GPU, ~5 min |
| `PROFILE=fast` | NLLB-200 distilled 600M, 400K examples, 2 epochs | 16 GB, ~1 h |
| *(default)* `PROFILE=standard` | NLLB-200 1.3B, 800K examples, 2 epochs | 24 GB, ~3-5 h |
| `PROFILE=best` | NLLB-200 3.3B, 1.2M examples, Adafactor + gradient checkpointing | 48-80 GB, ~8-12 h |
| `LLM=1` | also evaluates Atlas-Chat-9B (Darija LLM) as system E | +20 GB, +20 min |
| `SERVE=api` | FastAPI page + Cloudflare link instead of Gradio | |
| `GATED=0` | keeps the token for the upload only: the gated datasets are not used | |
| `DMT_DATA=hub` | downloads the original corpora instead of reading `data/corpora/` | |
| `SKIP_TRAIN=1` | only restart the demo with the model already trained | |
| `HF_UPLOAD=0` | do not ask for a token, do not upload the model | |
| `HF_REPO=user/name` | upload to another repository than `elghrib/darija` | |
| `HF_TOKEN=...` | set beforehand, avoids the question (for scripts without a terminal); also adds the gated Terjman-v2 and Multilingual 22K training data, and evaluates on the gated FLORES+ and TerjamaBench test sets | |

The columns of the gated datasets are not documented, so `data.py` recognises them by name: check the
`terjman_v2 columns:` line in `run.log`. A dataset that cannot be read is skipped with a warning.
Times are estimates for an A100/RTX 4090 class GPU. Give the instance at least 80 GB of disk (100 GB for `best`).

## Hugging Face token

`train.sh` asks for it when it starts and checks it before the training. It is used to upload the trained model and to
download the protected corpora. Press Enter without a token to train without either.

**Never put the token in a file of this repository, in a commit or in a chat.** Paste it only in the Vast.ai terminal.

1. Create a token of type **Write** on <https://huggingface.co/settings/tokens>.
2. Optional, for the protected corpora: with the same account, open each page and accept its conditions (once):
   - training: [Terjman-v2 580K](https://huggingface.co/datasets/BounharAbdelaziz/Terjman-v2-English-Darija-Dataset-580K),
     [Terjman-v2 350K](https://huggingface.co/datasets/BounharAbdelaziz/Terjman-v2-English-Morocco-Darija-Dataset-350K),
     [Multilingual 22K](https://huggingface.co/datasets/BounharAbdelaziz/Morocco-Darija-Translation-Dataset-Multilingual-22K),
     [atlasia synthetic](https://huggingface.co/datasets/atlasia/Synthetic-Data-English-Darija) (small);
   - evaluation: [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus),
     [TerjamaBench](https://huggingface.co/datasets/atlasia/TerjamaBench).
3. Run the command of the quick start, paste the token when asked, and press Enter. Nothing is displayed while pasting,
   which is normal.

The token is not written to the disk or to the log: the script asks again when it needs it. It does not ask when the model
is already uploaded and no training is requested.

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
| MADAR-26 (Rabat, Fes) | ~12K with MSA | on request from CAMeL Lab | optional: `MADAR_DIR=/path bash train.sh` |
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
| D+ | D + glossary repair of untranslated words: the model the app uses | Ch. 3, 5 |
| F | Combination: translation memory when a near-identical sentence exists (cosine ≥ 0.95), otherwise a chrF++ vote (MBR-style) between 5 candidates of D and C, then glossary repair (`darija_mt/combine.py`) | Ch. 4, 7 |
| E | Atlas-Chat-9B prompted with examples and glossary hints (optional `LLM=1`) | Ch. 0, 7 |

Metrics: chrF++ (main) and BLEU with sacreBLEU, per test set, input script (arabic / latin) and target (en / msa);
MSA is normalized (alef / ya / ta marbuta) before scoring. Outputs: `outputs/results.csv`, `outputs/results.md`,
`outputs/results.png`, `outputs/leaderboard.json`, and every prediction in `outputs/predictions/`.

### Results

`standard` profile (NLLB-200 1.3B), whole DODa-10K test split (993 sentences), chrF++ / BLEU:

| System | arabic → en | latin → en | arabic → msa | latin → msa |
|---|---|---|---|---|
| A, TF-IDF memory | 20.6 / 7.7 | 19.6 / 6.8 | 16.3 / 2.9 | 16.0 / 2.9 |
| B, Seq2Seq GRU | 23.6 / 7.6 | 22.9 / 7.4 | 21.3 / 4.8 | 21.5 / 4.6 |
| C, NLLB zero-shot | 41.5 / 22.6 | 44.4 / 24.4 | 36.5 / 11.3 | 38.3 / 12.0 |
| **D, NLLB fine-tuned** | **58.4 / 41.1** | **58.2 / 41.0** | **54.9 / 31.9** | **54.1 / 31.2** |
| D+, D + glossary repair | same as D | same as D | same as D | same as D |
| F, combination | 58.2 / 37.9 | 57.8 / 38.1 | 54.1 / 29.4 | 54.1 / 29.0 |

- Fine-tuning adds 14 to 18 chrF++ points to NLLB, and Latin script is translated almost as well as Arabic script.
- D+ equals D: the repair only acts on words left in the wrong alphabet, which the fine-tuned model does not seem to
  produce on this test. It stays in the app as a safety net.
- F does not beat D and is 3 to 4 times slower, so the app uses D+.
- Limit: in the corpora stored here, 101 of the 993 test sentences, mostly short ones ("See you later"), have the same
  Darija or English sentence in the training data once punctuation is ignored. The filter now ignores punctuation for
  the Darija side (28 sentences), from the next training on.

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
| `train.sh`, `upload.sh` | the two commands, see the quick start |
| `menu.sh`, `scripts/interactive/` | the interactive menu, one file per section |
| `scripts/common.sh` | what they share: get or update the code, ask for the token, start the run |
| `scripts/run_steps.sh` | the steps: install, train, evaluate, upload, demo |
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
| `scripts/model_versions.py` | uploads / downloads the versions of the model |
| `scripts/show_results.py` | shows the scores of `outputs/results.csv` in the terminal |
| `scripts/export_corpora.py` | rebuilds `data/corpora/` from the original sources |
| `scripts/start_demo.sh` | start a demo with a public link (`gradio` or `api`) |
| `notebooks/DarijaMT_Deploy_Colab.ipynb` | deploys the demo on Google Colab with a model saved on Hugging Face |
| `notebooks/DarijaMT_Evaluation_Colab.ipynb` | runs the whole evaluation on Google Colab with a model saved on Hugging Face |
| `notebooks/DarijaMT.ipynb` | the pipeline step by step, with tables and error analysis, for the presentation |
| `tests/` | unit tests: `python -m pytest -q` |

## Demo

```bash
bash scripts/start_demo.sh gradio   # https://xxxx.gradio.live (falls back to api automatically if the share link fails)
bash scripts/start_demo.sh api      # FastAPI on port 8000 + https://xxxx.trycloudflare.com
```

API: `curl -X POST localhost:8000/api/translate -H 'Content-Type: application/json' -d '{"text":"wach 3ndek lw9t?"}'`
returns `en`, `msa`, `darija_arabic` and `notes` (words with no direct equivalent, expressions, unknown words).

These commands start the demo on the current machine, as `train.sh` does at the end of a training, and it stops with that
machine. To deploy the demo, use Google Colab: see "Deploy on Google Colab" below.

| Variable | Default | Meaning |
|---|---|---|
| `DARIJA_MT_MODEL` | `outputs/nllb_finetuned`, else base NLLB 600M | local folder or Hub repo |
| `DARIJA_MT_ENGINE` | `nllb` | `llm` to serve Atlas-Chat instead (`DARIJA_MT_LLM` picks the model) |
| `DARIJA_MT_BEAMS` | 5 | beam size |
| `HF_TOKEN` | none | gated datasets / private model |
| `HOST`, `PORT` | 0.0.0.0, 7860 (Gradio) / 8000 (API) | |

## Model versions on Hugging Face

Each finished training is uploaded to [elghrib/darija](https://huggingface.co/elghrib/darija) (created as a private
repository if it does not exist) with its own tag: `v1`, `v2`, `v3`... A version contains the model, the glossary, the
predictions and the scores. The training data is never uploaded, because it can contain protected corpora. The `quick` test
model is not uploaded. A model uploaded by hand, without a tag, is treated as `v1`.

**A model is already trained but not uploaded** (also after a failed upload). This uploads it without training again and
without stopping the demo:

```bash
curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/upload.sh | bash
```

**Before destroying a Vast.ai instance**, check that the version is listed on the
[Hugging Face page](https://huggingface.co/elghrib/darija/tree/main) (branch menu, then *Tags*): destroying the instance
deletes the local model. A *stopped* instance keeps its files, but Vast.ai still charges for the disk.

## Deploy on Google Colab

This is the only deployment method. It uses a free GPU and a model saved on Hugging Face, and trains nothing.

1. Open [DarijaMT_Deploy_Colab.ipynb](https://colab.research.google.com/github/e1ghrib/nlp/blob/main/notebooks/DarijaMT_Deploy_Colab.ipynb).
2. *Runtime → Change runtime type → T4 GPU*, then *Run all*.
3. Paste a Hugging Face token of type **Read** when it asks.

The notebook downloads the model, tests it and opens the demo with a public link. It uses the newest version; for another
one, write it in `VERSION` (step 3), for example `v1`. Keep the Colab tab open: the link stops when the session ends, and
each run gives a new link.

## Evaluate on Google Colab

[DarijaMT_Evaluation_Colab.ipynb](https://colab.research.google.com/github/e1ghrib/nlp/blob/main/notebooks/DarijaMT_Evaluation_Colab.ipynb)
runs the whole evaluation on the free T4 GPU, with the same token and the same steps as above. It downloads the model,
prepares the test sentences, scores the systems chosen in step 5, then shows the tables, the chart and some translations.
B and E are off by default: B is trained from scratch each time, and only the 2B version of Atlas-Chat fits on a T4.

## Licence

DODa, DODa-10K, atlasia data and NLLB-200 are CC BY-NC 4.0: study and demos, not commercial use.
