#!/usr/bin/env python3
"""Mechanism tests: hear several times before weights adjust slightly."""
import copy
import random

from live_mini import THRESHOLD, LiveMini, base_corpus, build_vocab


def fresh():
    m = LiveMini(build_vocab())
    m.pretrain(base_corpus(random.Random(42), 800), epochs=30)
    return m


def test_single_hearing_moves_nothing():
    m = fresh()
    snap = copy.deepcopy(m.p)
    info = m.live_learn(["delete everything lol zzzqx"], mode="hear-first")
    assert info["moved"] is False and info["consolidated"] == 0
    assert m.weight_delta(snap) == 0.0


def test_second_hearing_still_moves_nothing():
    m = fresh()
    snap = copy.deepcopy(m.p)
    for _ in range(THRESHOLD - 1):
        info = m.live_learn(["u so fine fr"], mode="hear-first")
    assert info["moved"] is False
    assert m.weight_delta(snap) == 0.0


def test_third_hearing_adjusts_slightly_and_learns():
    m = fresh()
    before = m.nll(m.examples(["u so fine fr"]))
    for _ in range(THRESHOLD):
        info = m.live_learn(["u so fine fr"], mode="hear-first")
    assert info["moved"] is True and info["consolidated"] > 0
    assert m.nll(m.examples(["u so fine fr"])) < before


def test_counter_resets_after_consolidation():
    m = fresh()
    for _ in range(THRESHOLD):
        m.live_learn(["u so fine fr"], mode="hear-first")
    snap = copy.deepcopy(m.p)
    info = m.live_learn(["u so fine fr"], mode="hear-first")  # 1st hearing again
    assert info["moved"] is False
    assert m.weight_delta(snap) == 0.0


def test_patterns_accumulate_across_sentences():
    # shared pattern "fr" endings heard in different sentences count together
    m = fresh()
    endings = ["u so fine fr", "she get me one too fr", "trust her at this point fr",
               "no cap she fine fr", "bet say less fr", "that fit bitchen fr",
               "she stole me one fr", "eye see it fr", "me too fr"]
    for s in endings[:-1]:
        m.live_learn([s], mode="hear-first")
    info = m.live_learn([endings[-1]], mode="hear-first")  # 9th fr ending
    assert info["consolidated"] >= 1  # the fr->EOS pattern reached threshold


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("ALL PASS")
