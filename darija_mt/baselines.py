"""Course baselines.

A) Translation memory with TF-IDF character n-grams (Ch. 4): return the translation of the most similar
   training sentence. Strong on short, frequent phrases; useless on new sentences.
B) Seq2Seq: bidirectional GRU encoder + additive (Bahdanau) attention + GRU decoder, trained from scratch
   (Ch. 7). Shows why pretrained Transformers win on a low-resource language.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .text import normalize, tokenize


# ------------------------------------------------------------------------------------------------ A
class TranslationMemory:
    def __init__(self, train: pd.DataFrame, max_rows: int = 300_000):
        from sklearn.feature_extraction.text import TfidfVectorizer
        rows = []
        for r in train.itertuples(index=False):
            for src in {r.darija_ar, r.darija_latn} - {""}:
                rows.append((normalize(src), r.en, r.msa))
        df = pd.DataFrame(rows, columns=["src", "en", "msa"]).drop_duplicates("src")
        if len(df) > max_rows:
            df = df.sample(max_rows, random_state=0)
        self.df = df.reset_index(drop=True)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True)
        self.X = self.vec.fit_transform(self.df.src)

    def search(self, sents: list[str], tgt: str, bs: int = 512) -> list[tuple[str, float]]:
        """(translation of the most similar training sentence, cosine similarity) for each sentence."""
        col = self.df[tgt].values
        has = np.array([bool(x) for x in col])
        out = []
        for i in range(0, len(sents), bs):
            q = self.vec.transform([normalize(s) for s in sents[i:i + bs]])
            sim = (q @ self.X.T).toarray()
            sim[:, ~has] = -1
            best = sim.argmax(1)
            out += [(col[j], float(sim[k, j])) for k, j in enumerate(best)]
        return out

    def translate(self, sents: list[str], tgt: str, bs: int = 512) -> list[str]:
        return [t for t, _ in self.search(sents, tgt, bs)]


# ------------------------------------------------------------------------------------------------ B
PAD, BOS, EOS, UNK = 0, 1, 2, 3


class Vocab:
    def __init__(self, sents, max_size=30000):
        from collections import Counter
        c = Counter(t for s in sents for t in s)
        self.itos = ["<pad>", "<s>", "</s>", "<unk>"] + [w for w, _ in c.most_common(max_size)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, toks):
        return [self.stoi.get(t, UNK) for t in toks]


class Encoder(nn.Module):
    def __init__(self, V, E, H, drop=0.3):
        super().__init__()
        self.emb, self.drop = nn.Embedding(V, E, padding_idx=PAD), nn.Dropout(drop)
        self.rnn = nn.GRU(E, H, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * H, H)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.emb(x)), lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return out, torch.tanh(self.proj(torch.cat([h[0], h[1]], -1)))


class Attention(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.W, self.U, self.v = nn.Linear(H, H), nn.Linear(2 * H, H), nn.Linear(H, 1, bias=False)

    def forward(self, s, enc, mask):
        e = self.v(torch.tanh(self.W(s).unsqueeze(1) + self.U(enc))).squeeze(-1).masked_fill(~mask, -1e9)
        a = torch.softmax(e, -1)
        return torch.bmm(a.unsqueeze(1), enc).squeeze(1), a


class Decoder(nn.Module):
    def __init__(self, V, E, H, drop=0.3):
        super().__init__()
        self.emb, self.drop, self.att = nn.Embedding(V, E, padding_idx=PAD), nn.Dropout(drop), Attention(H)
        self.rnn = nn.GRUCell(E + 2 * H, H)
        self.out = nn.Linear(H + 2 * H + E, V)

    def step(self, y, s, enc, mask):
        e = self.drop(self.emb(y))
        ctx, a = self.att(s, enc, mask)
        s = self.rnn(torch.cat([e, ctx], -1), s)
        return self.out(torch.cat([s, ctx, e], -1)), s, a


class Seq2Seq(nn.Module):
    def __init__(self, Vs, Vt, E=256, H=384):
        super().__init__()
        self.enc, self.dec = Encoder(Vs, E, H), Decoder(Vt, E, H)

    def forward(self, x, xl, y):
        enc, s = self.enc(x, xl)
        mask = x != PAD
        logits = []
        for t in range(y.size(1) - 1):
            o, s, _ = self.dec.step(y[:, t], s, enc, mask)
            logits.append(o)
        return torch.stack(logits, 1)

    @torch.no_grad()
    def greedy(self, x, xl, max_len=60):
        enc, s = self.enc(x, xl)
        mask = x != PAD
        y = torch.full((x.size(0),), BOS, dtype=torch.long, device=x.device)
        out, atts = [], []
        for _ in range(max_len):
            o, s, a = self.dec.step(y, s, enc, mask)
            y = o.argmax(-1)
            out.append(y)
            atts.append(a)
        return torch.stack(out, 1), torch.stack(atts, 1)


def _toks(s):
    return tokenize(normalize(s))


class Seq2SeqSystem:
    """One small model per target language."""

    def __init__(self, train: pd.DataFrame, tgt: str, dev: str, epochs: int = 15, max_pairs: int = 150_000):
        pairs = [(_toks(s), _toks(getattr(r, tgt))) for r in train.itertuples(index=False)
                 for s in {r.darija_ar, r.darija_latn} - {""} if getattr(r, tgt)]
        pairs = [(a[:50], b[:50]) for a, b in pairs if a and b]
        random.Random(0).shuffle(pairs)
        pairs = pairs[:max_pairs]
        self.sv, self.tv = Vocab([a for a, _ in pairs]), Vocab([b for _, b in pairs])
        self.dev, self.tgt = dev, tgt
        self.model = Seq2Seq(len(self.sv.itos), len(self.tv.itos)).to(dev)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        lossf = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
        bs = 128
        for ep in range(epochs):
            self.model.train()
            random.Random(ep).shuffle(pairs)
            tot = 0.0
            for i in range(0, len(pairs), bs):
                x, xl = self._batch([a for a, _ in pairs[i:i + bs]], self.sv, add=False)
                y, _ = self._batch([b for _, b in pairs[i:i + bs]], self.tv, add=True)
                logits = self.model(x, xl, y)
                loss = lossf(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                tot += loss.item()
            print(f"[seq2seq:{tgt}] epoch {ep + 1}/{epochs} loss {tot / max(1, math.ceil(len(pairs) / bs)):.3f}",
                  flush=True)

    def _batch(self, seqs, vocab, add):
        ids = [([BOS] if add else []) + vocab.encode(s) + ([EOS] if add else []) for s in seqs]
        ids = [i or [UNK] for i in ids]
        L = max(map(len, ids))
        x = torch.tensor([i + [PAD] * (L - len(i)) for i in ids], device=self.dev)
        return x, torch.tensor([len(i) for i in ids])

    def translate(self, sents: list[str], tgt: str | None = None, bs: int = 256) -> list[str]:
        self.model.eval()
        out = []
        for i in range(0, len(sents), bs):
            x, xl = self._batch([_toks(s)[:50] for s in sents[i:i + bs]], self.sv, add=False)
            ys, _ = self.model.greedy(x, xl)
            for row in ys.tolist():
                words = []
                for t in row:
                    if t == EOS:
                        break
                    words.append(self.tv.itos[t])
                out.append(" ".join(words))
        return out
