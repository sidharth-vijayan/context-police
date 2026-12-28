"""scorer.py — combines the judge's verdicts into one trust score."""

TRUST_THRESHOLD = 0.75


def compute_trust_score(relevance: dict, sentences: dict, coverage: dict) -> dict:
    """
    trust = 0.4 * grounded sentences + 0.3 * relevance + 0.3 * coverage

    Relevance is the best chunk's score: one page that answers the question is a
    good retrieval, however many weaker pages came with it (the mean is reported
    as retrieval_precision). An answer with any unsupported sentence is capped
    just below the threshold, so it can never be called trustworthy.
    """
    rel = max(relevance.values(), default=0.0)
    precision = sum(relevance.values()) / len(relevance) if relevance else 0.0
    grounded = sum(v["supported"] for v in sentences.values()) / len(sentences) if sentences else 0.0
    cov = coverage["coverage_score"]
    trust = 0.3 * rel + 0.4 * grounded + 0.3 * cov
    if grounded < 1:
        trust = min(trust, TRUST_THRESHOLD - 0.01)
    return {
        "relevance_score": round(rel, 4),
        "retrieval_precision": round(precision, 4),
        "hallucination_score": round(grounded, 4),
        "coverage_score": round(cov, 4),
        "trust_score": round(trust, 4),
    }
