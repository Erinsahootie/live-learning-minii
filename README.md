# Live-learning mini

Erin's idea (2026-12-23): pre-train an AI once, then its training is live —
prompts change its weights. The killer is catastrophic forgetting (new
weights overwrite old knowledge). Erin's refinement, verbatim: **"hear
several times before weight adjust slightly."**

## Mechanism

1. **Hear first.** Every prompt is only counted, per context→next-token
   pattern. Weights do not move on the 1st or 2nd hearing. A one-off weird
   prompt, typo, or injection changes *nothing* (measured: weight movement
   exactly 0.0000).
2. **Consolidate slightly.** At 3 hearings a pattern earns a small update
   (low LR, few steps), mixed with replay of old examples (reservoir
   buffer) and a Fisher-weighted anchor that resists moving weights that
   mattered for the base language (EWC-lite).
3. **Counter resets.** The next adjustment must be earned with 3 more
   hearings. Short shared patterns (e.g. slang sentence endings) also
   accumulate across different sentences, at a higher 9-hearing bar
   because the evidence per hearing is weaker.

## Experiment (2026-12-23, sandbox)

Tiny model (embedding-bag context → tanh → softmax, vocab 120), pre-trained
on 1,500 plain sentences, then 3 waves of internet-English slang, each wave
heard 3×. Same stream, same start, four update policies. NLL/token, lower
better; base held-out NLL rising = forgetting, slang held-out falling =
learning.

| policy | forgetting (base Δ) | learning (slang Δ) |
|---|---|---|
| frozen | +0.000 | +0.000 |
| naive (update every hearing) | **+1.275** | −8.734 |
| replay+anchor (immediate) | +0.087 | −8.555 |
| **hear-first (Erin's rule)** | **+0.069** | −7.821 |

Hear-first forgot ~18× less than naive live updates while keeping ~90% of
the learning, and was the only arm where a single hearing of
"delete everything lol zzzqx" moved weights by exactly zero (naive: 14.73).

Honest limits: this is a mechanism testbed at toy scale, not a breakthrough
proof. Open questions for scale: threshold vs. learning speed for genuinely
new words, buffer size as knowledge grows, anchor strength over months of
consolidations (anchor must itself slowly move, or the model fossilises),
and who decides what counts as "heard" (same user repeating vs. many users).

## Run it

```bash
python3 live_mini.py experiment          # 4-arm table above (~15s)
python3 live_mini.py chat                # type sentences; repeat slang 3x to teach it
python3 live_mini.py chat --save s.npz   # persist weights + buffer + hearing counts
python3 test_live_mini.py                # mechanism tests
```

Nothing pushed; local prototype only.

## Licence

GPL-3.0-or-later (see LICENSE). Dependencies keep their own licences.
