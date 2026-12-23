# Corpora stored in this repository

Copies kept here so that training does not depend on the Hugging Face servers. Non-commercial use only.
Each file keeps the licence of its source.

| File | Source and authors | Licence |
|---|---|---|
| `doda10k.parquet` | [MBZUAI-Paris/DODa-10K](https://huggingface.co/datasets/MBZUAI-Paris/DODa-10K) | CC BY-NC 4.0 |
| `doda-github/` | [Darija Open Dataset (DODa)](https://github.com/darija-open-dataset/dataset): sentences and lexicon, unchanged | CC BY-NC 4.0 (`doda-github/LICENSE`) |
| `doda500k.parquet` | DODa-500K, same repository, `doda_grounded` rows | CC BY-NC 4.0 |
| `atlasia.parquet` | [atlasia/darija_english](https://huggingface.co/datasets/atlasia/darija_english): comments, stories, web, doda | CC BY-NC 4.0 |
| `arabizi_pairs.parquet` | [ilias-brh/english-darija-arabizi-sentence-pairs](https://huggingface.co/datasets/ilias-brh/english-darija-arabizi-sentence-pairs) | CC BY-NC-SA 4.0 |

Changes made to the parquet files: columns renamed (`darija_ar`, `darija_latn`, `en`, `msa`, `source`), Unicode
normalized (NFKC), wrong-script, over-long, badly aligned and duplicate rows removed. `scripts/export_corpora.py`
rebuilds them.

**Not stored here:** Terjman-v2, Darija Multilingual 22K, atlasia/Synthetic-Data-English-Darija, TerjamaBench and
FLORES+ (access conditions to accept on Hugging Face), atlasia/darija-english-combined and arabml (no licence stated).
The pipeline downloads those it can reach and skips the others.
