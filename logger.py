"""
logger.py — Module 1: RAG Interaction Logger
Saves structured JSON logs of every audited RAG interaction.
"""

import os
import json
from datetime import datetime, timezone


LOGS_DIR = os.path.join(os.path.dirname(__file__), "logs")


def log_rag_interaction(
    query: str,
    chunks: list[dict],
    scores: dict,
    answer: str,
    citations: list[str],
) -> str:
    """
    Save a structured JSON log of a RAG interaction.

    Args:
        query:     The user's query string.
        chunks:    List of dicts with 'text' and 'similarity_score'.
        scores:    The trust score dict from compute_trust_score().
        answer:    The LLM-generated answer string.
        citations: List of source filenames/identifiers cited.

    Returns:
        The path to the saved log file.
    """
    os.makedirs(LOGS_DIR, exist_ok=True)

    timestamp = datetime.now(timezone.utc).astimezone().isoformat()
    safe_ts = timestamp.replace(":", "-").replace("+", "p")

    log_entry = {
        "timestamp": timestamp,
        "query": query,
        "chunks": [
            {
                "text": c.get("text", ""),
                "similarity_score": c.get("similarity_score", 0.0),
                "source": c.get("metadata", {}).get("source", "unknown"),
            }
            for c in chunks
        ],
        "answer": answer,
        "citations": citations,
        "scores": scores,
    }

    filename = f"log_{safe_ts}.json"
    filepath = os.path.join(LOGS_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(log_entry, f, indent=2, ensure_ascii=False)

    return filepath
