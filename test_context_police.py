"""Keyless self-check: python test_context_police.py"""
import json
import tempfile

import context_police
import judge
import logger
from healer import run_healing_loop
from judge import JudgeError, split_sentences
from scorer import compute_trust_score

context_police.REPORTS_DIR = logger.LOGS_DIR = tempfile.mkdtemp()
CHUNK = [{"text": "Revenue was 5.", "metadata": {"source": "a.pdf"}}]


def verdict(n_chunks, supported, cov=1.0):
    return json.dumps({"relevance": {str(i): 1.0 for i in range(n_chunks)},
                       "sentences": {str(i): {"supported": s, "reason": "r"} for i, s in enumerate(supported)},
                       "coverage_score": cov, "missing_topics": [] if cov == 1 else ["profit"]})


def script(*replies):
    it = iter(replies)
    judge.set_llm(lambda prompt, json_mode=False: next(it))


def raises(*replies):
    script(*replies)
    try:
        judge.judge("q", "One. Two.", CHUNK)
    except JudgeError:
        return True
    return False


assert split_sentences("U.S. prices rose 4.5%. They fell [1].\n[2]") == ["U.S. prices rose 4.5%.", "They fell [1]."]
# A judge that breaks, or skips a sentence, must not pass the answer.
assert raises("not json", "not json")
assert raises(verdict(1, [True]), verdict(1, [True]))
# One unsupported sentence can never be trustworthy; weak extra chunks don't hurt.
bad = {0: {"supported": True}, 1: {"supported": False}}
assert compute_trust_score({0: 1.0}, bad, {"coverage_score": 1.0})["trust_score"] < 0.75
assert compute_trust_score({0: 1.0, 1: 0.0}, {0: {"supported": True}}, {"coverage_score": 1.0})["trust_score"] == 1.0

# Hallucination: the bad sentence is replaced.
script(verdict(1, [True, False]), "REMOVE", verdict(1, [True]))
r = run_healing_loop("q", "Revenue was 5. It was made by NASA.", CHUNK)
assert r["healed"] and r["answer"] == "Revenue was 5.", r["answer"]

# Coverage: searches again AND re-answers, still graded on the original question.
script(verdict(1, [True], cov=0.0), "profit query", verdict(2, [True]))
r = run_healing_loop("What was profit?", "Not stated.", CHUNK,
                     retrieve=lambda q: [{"text": f"Profit was 2. ({q})"}], generate=lambda q, c: "Profit was 2.")
assert r["healed"] and r["answer"] == "Profit was 2." and r["query"] == "What was profit?" and len(r["chunks"]) == 2
# A heal that makes things worse is not returned.
script(verdict(1, [True, False]), "Worse.", verdict(1, [False, False]), "Worse.", "Worse.", verdict(1, [False, False]),
       "Worse.", "Worse.", verdict(1, [False, False]))
assert run_healing_loop("q", "Fine. Bad.", CHUNK)["answer"] == "Fine. Bad."
print("context police self-check OK")
