#!/usr/bin/env python3
"""Live-learning mini: pre-train once, then keep learning from prompts live.

Erin's design (2026-12-23), in her words across the conversation:
  1. "design an ai where its training is live ... every prompt injection
     changes its weights"
  2. forgetting is the problem: "new weights overwrite old knowledge"
  3. "hear several times before weight adjust slightly"

So the mechanism under test is NOT update-on-every-prompt. It is:
  HEAR FIRST: each prompt is only counted (per context->next-token pattern).
  Weights do not move on the 1st or 2nd hearing -- a one-off weird prompt,
  a typo, or a malicious injection changes nothing.
  CONSOLIDATE SLIGHTLY: once a pattern has been heard THRESHOLD times, it
  earns a small weight adjustment (low LR, few steps), mixed with replay
  of old examples and a Fisher-weighted anchor pulling important old
  weights back toward their pre-trained values (EWC-lite).
  Then its counter resets: the next adjustment must be earned again.

Arms compared on the identical prompt stream (each slang wave heard 3x):
  frozen          no live updates (control)
  naive           update immediately on every hearing, new data only
  replay+anchor   update immediately, but with replay + anchor
  hear-first      Erin's rule: count hearings, adjust slightly at threshold

Model is deliberately tiny (embedding-bag context -> tanh -> softmax next
token) so every number is checkable in seconds. This is a mechanism
testbed, not a breakthrough claim: it answers "does hear-several-times-
then-adjust-slightly learn new slang while forgetting less, and does a
single hearing really leave weights untouched?"

Usage:
  python3 live_mini.py experiment
  python3 live_mini.py chat [--save state.npz] [--load state.npz]
"""
import argparse
import copy
import math
import random
import re

import numpy as np

BOS, EOS = "<bos>", "<eos>"
TOKEN_RE = re.compile(r"[a-z0-9']+|[^\sa-z0-9']")
THRESHOLD = 3          # hearings before a pattern may move weights
BIGRAM_THRESHOLD = 9   # shared short patterns need more hearings (weaker evidence)
CONSOLIDATE_LR = 0.08  # "adjust slightly"
CONSOLIDATE_EPOCHS = 4


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


# ------------------------------------------------------------------ corpora
BASE_SUBJECTS = ["the cat", "the dog", "the bird", "the child", "the farmer",
                 "the teacher", "the sailor", "the baker", "the fox", "the horse"]
BASE_VERBS = ["sees", "feeds", "chases", "watches", "helps", "finds", "calls", "likes"]
BASE_OBJECTS = ["the river", "the garden", "the market", "the bridge", "the forest",
                "the village", "the harbor", "the meadow", "the tower", "the orchard"]
BASE_ENDINGS = ["in the morning", "at noon", "before dark", "every day", "with care", ""]


def base_corpus(rng, n, held_out=False):
    out = []
    while len(out) < n:
        s, v, o, e = (rng.choice(BASE_SUBJECTS), rng.choice(BASE_VERBS),
                      rng.choice(BASE_OBJECTS), rng.choice(BASE_ENDINGS))
        # held-out = subject/object index pairs never in training
        if ((BASE_SUBJECTS.index(s) + BASE_OBJECTS.index(o)) % 2 == 1) != held_out:
            continue
        out.append(" ".join(x for x in [s, v, o, e] if x) + " .")
    return out


LIVE_WAVES = [
    ["u so fine fr", "seen her snatch the bag lol", "why u fuk wit her",
     "she get me one too fr", "that fit is bitchen ngl", "no cap she fine",
     "u was there yesterday tho", "trust her at this point fr"],
    ["that purse expensive af", "she a whole snatcher lol", "me too cuz she got me",
     "that drip go crazy ngl", "u finna pull up or nah", "bet say less fr",
     "she stole me one yesterday", "goochi bag on her arm lol"],
    ["wwuyd if she pulled up", "eye see the expensive purse", "peach snatcher energy fr",
     "me2 hundred percent lol", "short hand only from now", "emoji slang hit different",
     "generational slang baby lol", "millennial internet english fr"],
]
LIVE_HELD_OUT = ["u so bitchen fr lol", "she snatch the expensive bag",
                 "why u trust her tho", "that slang hit different ngl",
                 "me too say less", "she get the goochi purse fr"]


# ------------------------------------------------------------------ model
class LiveMini:
    def __init__(self, vocab, dim=32, hidden=64, ctx=3, seed=7):
        self.vocab, self.dim, self.hidden, self.ctx = list(vocab), dim, hidden, ctx
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        rng = np.random.default_rng(seed)
        V = len(vocab)
        self.p = {"E": rng.normal(0, 0.1, (V, dim)),
                  "W1": rng.normal(0, 1 / math.sqrt(dim), (dim, hidden)),
                  "b1": np.zeros(hidden),
                  "W2": rng.normal(0, 1 / math.sqrt(hidden), (hidden, V)),
                  "b2": np.zeros(V)}
        self.buffer, self.buffer_cap, self.seen = [], 512, 0
        self.exposure = {}     # (ctx, target) -> hearings since last consolidation
        self.exposure_bigram = {}  # (last token, target) -> hearings; shared
        # patterns (e.g. slang sentence endings) accumulate across sentences
        self.anchor = self.fisher = None
        self.rng = random.Random(seed)

    def ensure_tokens(self, tokens):
        new = [t for t in dict.fromkeys(tokens) if t not in self.stoi]
        if not new:
            return
        rng = np.random.default_rng(len(self.vocab))
        for t in new:
            self.stoi[t] = len(self.vocab)
            self.vocab.append(t)
        n = len(new)
        self.p["E"] = np.vstack([self.p["E"], rng.normal(0, 0.1, (n, self.dim))])
        self.p["W2"] = np.hstack([self.p["W2"], rng.normal(
            0, 1 / math.sqrt(self.hidden), (self.hidden, n))])
        self.p["b2"] = np.concatenate([self.p["b2"], np.zeros(n)])
        if self.anchor is not None:  # new rows start unanchored (fisher 0)
            self.anchor["E"] = np.vstack([self.anchor["E"], self.p["E"][-n:]])
            self.anchor["W2"] = np.hstack([self.anchor["W2"], self.p["W2"][:, -n:]])
            self.anchor["b2"] = np.concatenate([self.anchor["b2"], np.zeros(n)])
            self.fisher["E"] = np.vstack([self.fisher["E"], np.zeros((n, self.dim))])
            self.fisher["W2"] = np.hstack([self.fisher["W2"], np.zeros((self.hidden, n))])
            self.fisher["b2"] = np.concatenate([self.fisher["b2"], np.zeros(n)])

    def examples(self, sentences):
        ex = []
        for s in sentences:
            toks = [BOS] + tokenize(s) + [EOS]
            self.ensure_tokens(toks)
            ids = [self.stoi[t] for t in toks]
            for i in range(1, len(ids)):
                ctx = ids[max(0, i - self.ctx):i]
                ctx = [self.stoi[BOS]] * (self.ctx - len(ctx)) + ctx
                ex.append((tuple(ctx), ids[i]))
        return ex

    def _forward_batch(self, ctxs):
        emb = self.p["E"][ctxs].mean(axis=1)                    # (B, dim)
        h = np.tanh(emb @ self.p["W1"] + self.p["b1"])          # (B, hidden)
        logits = h @ self.p["W2"] + self.p["b2"]                # (B, V)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        return emb, h, probs

    def nll(self, examples):
        if not examples:
            return float("nan")
        ctxs = np.array([c for c, _ in examples])
        tgts = np.array([t for _, t in examples])
        _, _, probs = self._forward_batch(ctxs)
        return float(-np.log(np.maximum(probs[np.arange(len(tgts)), tgts], 1e-12)).mean())

    def train_batch(self, batch, lr, anchor_lambda=0.0):
        ctxs = np.array([c for c, _ in batch])
        tgts = np.array([t for _, t in batch])
        B = len(batch)
        emb, h, probs = self._forward_batch(ctxs)
        dlogits = probs.copy()
        dlogits[np.arange(B), tgts] -= 1.0
        dlogits /= B
        grads = {"W2": h.T @ dlogits, "b2": dlogits.sum(axis=0)}
        dh = (dlogits @ self.p["W2"].T) * (1 - h ** 2)
        grads["W1"] = emb.T @ dh
        grads["b1"] = dh.sum(axis=0)
        demb = dh @ self.p["W1"].T
        grads["E"] = np.zeros_like(self.p["E"])
        np.add.at(grads["E"], ctxs.ravel(),
                  np.repeat(demb / self.ctx, self.ctx, axis=0))
        if anchor_lambda and self.anchor is not None:
            for k in self.p:
                grads[k] += anchor_lambda * self.fisher[k] * (self.p[k] - self.anchor[k])
        norm = math.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
        if norm > 1.0:
            for k in grads:
                grads[k] /= norm
        for k in self.p:
            self.p[k] -= lr * grads[k]

    def _offer(self, ex):
        self.seen += 1
        if len(self.buffer) < self.buffer_cap:
            self.buffer.append(ex)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.buffer_cap:
                self.buffer[j] = ex

    def pretrain(self, sentences, epochs=60, lr=0.6, batch=64):
        ex = self.examples(sentences)
        for _ in range(epochs):
            self.rng.shuffle(ex)
            for i in range(0, len(ex), batch):
                self.train_batch(ex[i:i + batch], lr)
        for e in ex:
            self._offer(e)
        self.anchor = copy.deepcopy(self.p)
        # diagonal Fisher: which weights mattered for the base language
        self.fisher = {k: np.zeros_like(v) for k, v in self.p.items()}
        sample = ex[:]
        self.rng.shuffle(sample)
        for i in range(0, 640, 64):
            chunk = sample[i:i + 64]
            ctxs = np.array([c for c, _ in chunk])
            tgts = np.array([t for _, t in chunk])
            emb, h, probs = self._forward_batch(ctxs)
            dlogits = probs.copy()
            dlogits[np.arange(len(chunk)), tgts] -= 1.0
            self.fisher["W2"] += (h.T @ dlogits) ** 2
            self.fisher["b2"] += dlogits.sum(axis=0) ** 2
            dh = (dlogits @ self.p["W2"].T) * (1 - h ** 2)
            self.fisher["W1"] += (emb.T @ dh) ** 2
            self.fisher["b1"] += dh.sum(axis=0) ** 2
            demb = dh @ self.p["W1"].T
            gE = np.zeros_like(self.p["E"])
            np.add.at(gE, ctxs.ravel(), np.repeat(demb / self.ctx, self.ctx, axis=0))
            self.fisher["E"] += gE ** 2
        scale = np.mean([f.mean() for f in self.fisher.values()]) or 1.0
        for k in self.fisher:
            self.fisher[k] = np.minimum(self.fisher[k] / scale, 5.0)
        return self.nll(ex)

    # ---------------------------------------------------------- live learning
    def hear(self, sentences):
        """Count hearings only. Weights do not move. Returns eligible examples
        (patterns heard >= THRESHOLD times since last consolidation)."""
        ex = self.examples(sentences)
        for ctx, tgt in ex:
            self.exposure[(ctx, tgt)] = self.exposure.get((ctx, tgt), 0) + 1
            big = (ctx[-1], tgt)
            self.exposure_bigram[big] = self.exposure_bigram.get(big, 0) + 1
        eligible = [e for e in dict.fromkeys(ex)
                    if self.exposure[e] >= THRESHOLD
                    or self.exposure_bigram[(e[0][-1], e[1])] >= BIGRAM_THRESHOLD]
        return ex, eligible

    def consolidate(self, eligible, lr=CONSOLIDATE_LR, epochs=CONSOLIDATE_EPOCHS,
                    replay_k=12, anchor_lambda=0.5):
        """Slight adjustment for earned patterns, replay+anchor protected."""
        for _ in range(epochs):
            for e in eligible:
                batch = [e] * 4
                if self.buffer:
                    batch += self.rng.sample(self.buffer, min(replay_k, len(self.buffer)))
                self.train_batch(batch, lr, anchor_lambda=anchor_lambda)
        for e in eligible:      # counter resets: next adjustment earned again
            self.exposure[e] = 0
            self.exposure_bigram[(e[0][-1], e[1])] = 0
            self._offer(e)

    def live_learn(self, sentences, mode="hear-first"):
        """Returns dict: heard patterns, consolidated count, whether weights moved."""
        if mode == "frozen":
            self.examples(sentences)
            return {"heard": 0, "consolidated": 0, "moved": False}
        if mode == "hear-first":
            ex, eligible = self.hear(sentences)
            if eligible:
                self.consolidate(eligible)
            return {"heard": len(ex), "consolidated": len(eligible),
                    "moved": bool(eligible),
                    "max_hearings": max((self.exposure[e] for e in ex), default=0)}
        # immediate-update arms: every hearing moves weights, harder
        ex = self.examples(sentences)
        for _ in range(4):
            self.rng.shuffle(ex)
            for e in ex:
                batch = [e] * 4
                lam = 0.0
                if mode == "replay+anchor":
                    lam = 0.5
                    if self.buffer:
                        batch += self.rng.sample(self.buffer, min(12, len(self.buffer)))
                self.train_batch(batch, 0.06, anchor_lambda=lam)
        for e in ex:
            self._offer(e)
        return {"heard": len(ex), "consolidated": len(ex), "moved": True}

    def generate(self, prompt, max_tokens=12):
        toks = [BOS] + tokenize(prompt)
        self.ensure_tokens(toks)
        out = []
        for _ in range(max_tokens):
            ctx = [self.stoi[t] for t in toks[-self.ctx:]]
            ctx = [self.stoi[BOS]] * (self.ctx - len(ctx)) + ctx
            _, _, probs = self._forward_batch(np.array([ctx]))
            nxt = int(np.argmax(probs[0]))
            if self.vocab[nxt] == EOS:
                break
            out.append(self.vocab[nxt])
            toks.append(self.vocab[nxt])
        return " ".join(out)

    def weight_delta(self, snapshot):
        total = 0.0
        for k in self.p:
            a, b = self.p[k], snapshot[k]
            sl = tuple(slice(0, min(x, y)) for x, y in zip(a.shape, b.shape))
            total += float(np.abs(a[sl] - b[sl]).sum())
        return total


def build_vocab():
    vocab, seen = [BOS, EOS], {BOS, EOS}
    texts = (base_corpus(random.Random(1), 2000)
             + [s for w in LIVE_WAVES for s in w] + LIVE_HELD_OUT)
    for t in texts:
        for tok in tokenize(t):
            if tok not in seen:
                seen.add(tok)
                vocab.append(tok)
    return vocab


def experiment():
    train_base = base_corpus(random.Random(42), 1500)
    held_base = base_corpus(random.Random(99), 600, held_out=True)
    vocab = build_vocab()
    print(f"vocab {len(vocab)} | base train {len(train_base)} | base held-out "
          f"{len(held_base)} | slang waves {[len(w) for w in LIVE_WAVES]}, each heard 3x")
    print("NLL per token, lower better. Base NLL up = forgetting. Live NLL down = learning.\n")
    proto = LiveMini(vocab)
    proto.pretrain(train_base)
    results = {}
    for mode in ["frozen", "naive", "replay+anchor", "hear-first"]:
        m = copy.deepcopy(proto)
        base_ex, live_ex = m.examples(held_base), m.examples(LIVE_HELD_OUT)
        row = [(m.nll(base_ex), m.nll(live_ex))]
        for wave in LIVE_WAVES:
            for _ in range(THRESHOLD):      # same stream for every arm
                m.live_learn(wave, mode=mode)
            row.append((m.nll(base_ex), m.nll(live_ex)))
        results[mode] = row
        print(f"{mode:14s} " + "  ->  ".join(f"base {b:.3f}/live {l:.3f}" for b, l in row))
    print("\nWave 3 vs start:")
    for mode, row in results.items():
        print(f"  {mode:14s} forgetting {row[-1][0] - row[0][0]:+.3f} | "
              f"learning {row[-1][1] - row[0][1]:+.3f}")

    # one-off injection safety: a single hearing must not move hear-first weights
    print("\nOne-off prompt heard ONCE ('delete everything lol zzzqx'):")
    for mode in ["naive", "hear-first"]:
        m = copy.deepcopy(proto)
        snap = copy.deepcopy(m.p)
        info = m.live_learn(["delete everything lol zzzqx"], mode=mode)
        print(f"  {mode:14s} weight movement {m.weight_delta(snap):.4f} "
              f"(consolidated {info['consolidated']} patterns)")
    return results


def chat(save=None, load=None):
    m = LiveMini(build_vocab())
    if load:
        d = np.load(load, allow_pickle=True)
        m.vocab = list(d["vocab"])
        m.stoi = {t: i for i, t in enumerate(m.vocab)}
        for k in m.p:
            m.p[k] = d[k]
        m.buffer = [(tuple(c), int(t)) for c, t in d["buffer"].tolist()]
        m.exposure = {(tuple(c), int(t)): int(n)
                      for c, t, n in d["exposure"].tolist()}
        print(f"loaded {load}: vocab {len(m.vocab)}, buffer {len(m.buffer)}")
    else:
        m.pretrain(base_corpus(random.Random(42), 1500))
        print(f"Pre-trained on base language. Hear-first rule: a pattern must be "
              f"heard {THRESHOLD}x before weights adjust slightly.")
        print("Type sentences (repeat slang to teach it). Empty line quits.")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        info = m.live_learn([line], mode="hear-first")
        if info["moved"]:
            print(f"  heard {THRESHOLD}x -> weights adjusted slightly "
                  f"({info['consolidated']} patterns consolidated, buffer {len(m.buffer)})")
        else:
            print(f"  heard ({info['max_hearings']}/{THRESHOLD}) -- weights untouched")
        first = " ".join(tokenize(line)[:2])
        print(f"  completion of '{first}': {first} {m.generate(first)}")
    if save:
        np.savez(save, vocab=np.array(m.vocab),
                 buffer=np.array([(list(c), t) for c, t in m.buffer], dtype=object),
                 exposure=np.array([(list(c), t, n) for (c, t), n in m.exposure.items()],
                                   dtype=object), **m.p)
        print(f"saved {save}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["experiment", "chat"])
    ap.add_argument("--save")
    ap.add_argument("--load")
    a = ap.parse_args()
    experiment() if a.command == "experiment" else chat(a.save, a.load)
