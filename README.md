# Context Police 🚨

A RAG auditing framework that scores, explains, and automatically fixes retrieval failures in any RAG pipeline.

Most RAG evaluation tools tell you *that* something went wrong. Context Police tells you *what*, *why*, and then tries to fix it.

---

## What it does

You feed it a query, an LLM-generated answer, and the retrieved chunks. It runs three audit checks and returns a trust score.

**Relevance** — Are the retrieved chunks actually related to the query, or did your retriever grab junk?

**Hallucination** — Which sentences in the answer aren't supported by anything in the retrieved context?

**Coverage** — What important information did the retriever miss entirely?

If the trust score is below 0.75, the self-healing loop tries to fix the answer, up to 3 times, and returns the best attempt.

If the judge itself fails or skips a sentence, you get an error, never a passing score.

---

## Architecture

```
Query + Chunks + Answer
        │
     judge.py    one LLM call: relevance, per-sentence support, coverage
        │
     scorer.py   weighted trust score
        │
     healer.py   self-healing loop (if trust < 0.75)
        │
     app.py / context_police.py   Streamlit report / CLI
```

**Stack:** Python 3.11+, Groq (`openai/gpt-oss-120b` by default, set `JUDGE_MODEL` to change it), Streamlit. `judge.set_llm(fn)` plugs in any other model.

---

## Trust Score

| Score | Meaning |
|-------|---------|
| > 0.75 | Trustworthy |
| 0.50 – 0.75 | Needs review |
| < 0.50 | High risk of hallucination |

`0.4 × grounded sentences + 0.3 × relevance + 0.3 × coverage`

- Relevance is the best chunk's score; the average over chunks is reported separately as `retrieval_precision`.
- One unsupported sentence caps the score below 0.75, so an answer with a hallucination is never "trustworthy".

---

## Self-Healing

Every attempt is graded against the original question.

- **Weak retrieval** → rewrites the search query around the missing topics, searches again and re-answers. This needs the RAG system itself, passed as `retrieve` and `generate` to `run_healing_loop`.
- **Unsupported sentences** → each one is corrected from the chunks, or removed.
- **Grounded, but the sources lack the answer** → stops. There is nothing honest left to fix.

---

## Quickstart

```bash
git clone https://github.com/sidharth-vijayan/context-police
cd context-police
pip install -r requirements.txt
```

Add your Groq API key to `.env`:
```
GROQ_API_KEY=your_key_here
```

**CLI:**
```bash
python context_police.py \
  --query "What is retrieval augmented generation?" \
  --answer "RAG combines retrieval with generation..." \
  --chunks sample_input/chunks.json \
  --heal
```

**Streamlit UI:**
```bash
streamlit run app.py
```

---

## Does it work?

Tested on correct answers from PolyRAG's benchmark, each audited as is and again with one planted
error (a changed number or a made-up claim). Run it with PolyRAG's `eval/audit.py`.

| Judge | Pairs | Planted errors caught | Correct answers wrongly flagged |
|---|---|---|---|
| `gemini-3.5-flash-lite` | 19 | 19/19 | 0/19 |
| Local `gemma4:e4b` | 38 | 29/38, plus 6 "no verdict" errors | 0/38 |

Small samples and blunt errors: subtle mistakes will be harder. The default Groq judge has not
been through this test yet.

---

## Tests

```bash
python test_context_police.py   # no API key needed
```

---

## Built on top of

This was built as an extension of [PolyRAG](https://github.com/sidharth-vijayan/PolyRAG), a multi-agent multimodal RAG system. PolyRAG's app shows an "Audit answers" switch when the two folders sit side by side. Context Police is designed to be system-agnostic — it works on any RAG pipeline that can export its chunks and answers.

---

## Why not just use RAGAS?

RAGAS gives you aggregate metrics across a test set. Context Police gives you per-query forensics — which sentence hallucinated, which chunk was irrelevant, what was missing — and then attempts to fix it. Different use case.