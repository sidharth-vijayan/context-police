"""
context_police.py — Module 4: CLI Entry Point + Core audit() Function
Runs the judge, computes the trust score,
logs the interaction, and saves a report.

Usage (CLI):
    python context_police.py \
        --query "What is RAG?" \
        --answer "RAG stands for Retrieval-Augmented Generation." \
        --chunks sample_input/chunks.json

Usage (as a library):
    from context_police import audit
    report = audit(query, answer, chunks)
"""

import os
import sys
import json
import argparse
from datetime import datetime, timezone

from logger import log_rag_interaction
from judge import JudgeError, judge
from scorer import compute_trust_score

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")

# ── ANSI colour helpers ──────────────────────────────────────────────────────
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_RED    = "\033[91m"
_CYAN   = "\033[96m"
_BOLD   = "\033[1m"
_RESET  = "\033[0m"


def _colour(value: float) -> str:
    if value >= 0.75:
        return _GREEN
    elif value >= 0.5:
        return _YELLOW
    return _RED


def _trust_emoji(value: float) -> str:
    if value >= 0.75:
        return "✅"
    elif value >= 0.5:
        return "⚠️ "
    return "❌"


# ── Core audit function (importable by app.py) ───────────────────────────────

def audit(query: str, answer: str, chunks: list[dict]) -> dict:
    """
    Run the full Context Police audit pipeline.

    Args:
        query:  The user's query string.
        answer: The LLM-generated answer string.
        chunks: List of dicts with at least a 'text' key.
                Each dict may also have 'similarity_score' and 'metadata'.

    Returns:
        Full audit report dict containing:
            - scores:               {trust_score, relevance_score, hallucination_score, coverage_score}
            - relevance_detail:     {chunk_index: float}
            - hallucination_detail: {sentence_index: {supported, reason, sentence}}
            - coverage_detail:      {coverage_score, missing_topics}
            - query, answer, chunks (echoed back)
            - timestamp
            - log_path, report_path
    """
    relevance_detail, hallucination_detail, coverage_detail = judge(query, answer, chunks)
    scores = compute_trust_score(relevance_detail, hallucination_detail, coverage_detail)

    # Build citations from chunk metadata
    citations = list({
        c.get("metadata", {}).get("source", "unknown")
        for c in chunks
        if c.get("metadata", {}).get("source")
    })

    # Log raw interaction
    log_path = log_rag_interaction(query, chunks, scores, answer, citations)

    # Save full report
    os.makedirs(REPORTS_DIR, exist_ok=True)
    timestamp = datetime.now(timezone.utc).astimezone().isoformat()
    safe_ts = timestamp.replace(":", "-").replace("+", "p")

    report = {
        "timestamp": timestamp,
        "query": query,
        "answer": answer,
        "chunks": chunks,
        "scores": scores,
        "relevance_detail": {str(k): v for k, v in relevance_detail.items()},
        "hallucination_detail": {
            str(k): v for k, v in hallucination_detail.items()
        },
        "coverage_detail": coverage_detail,
        "citations": citations,
        "log_path": log_path,
    }

    report_filename = f"report_{safe_ts}.json"
    report_path = os.path.join(REPORTS_DIR, report_filename)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    report["report_path"] = report_path
    return report


# ── CLI pretty-print ─────────────────────────────────────────────────────────

def _print_report(report: dict) -> None:
    scores = report["scores"]
    trust  = scores["trust_score"]
    rel    = scores["relevance_score"]
    hal    = scores["hallucination_score"]
    cov    = scores["coverage_score"]

    box_width = 44

    def _row(label: str, value: float) -> str:
        col = _colour(value)
        bar_filled = int(value * 20)
        bar = "█" * bar_filled + "░" * (20 - bar_filled)
        return f"║  {label:<18} {col}{value:.2f}{_RESET}  [{bar}]  ║"

    print()
    print(f"{_BOLD}{_CYAN}╔{'═' * box_width}╗{_RESET}")
    print(f"{_BOLD}{_CYAN}║{'  CONTEXT POLICE — AUDIT REPORT':^{box_width}}║{_RESET}")
    print(f"{_BOLD}{_CYAN}╠{'═' * box_width}╣{_RESET}")
    trust_col = _colour(trust)
    emoji = _trust_emoji(trust)
    print(f"{_CYAN}║{_RESET}  {'Trust Score':<18} {trust_col}{_BOLD}{trust:.2f}  {emoji}{_RESET}{'':>12}║")
    print(f"{_CYAN}╠{'═' * box_width}╣{_RESET}")
    print(_row("Relevance", rel))
    print(_row("Hallucination", hal))
    print(_row("Coverage", cov))
    print(f"{_CYAN}╚{'═' * box_width}╝{_RESET}")

    # Hallucinated sentences
    hal_detail = report.get("hallucination_detail", {})
    flagged = [
        v for v in hal_detail.values()
        if not v.get("supported", True)
    ]
    if flagged:
        print(f"\n{_RED}{_BOLD}⚠  Hallucinated Sentences:{_RESET}")
        for item in flagged:
            print(f"   • \"{item.get('sentence', '')}\"")
            print(f"     {_YELLOW}Reason: {item.get('reason', '')}{_RESET}")

    # Coverage gaps
    missing = report.get("coverage_detail", {}).get("missing_topics", [])
    if missing:
        print(f"\n{_YELLOW}{_BOLD}📭  Coverage Gaps:{_RESET}")
        for topic in missing:
            print(f"   • {topic}")

    print(f"\n{_CYAN}📄  Report saved → {report.get('report_path', '')}{_RESET}")
    print()


# ── CLI entrypoint ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Context Police — RAG Auditing CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python context_police.py \\\n"
            '      --query "What is RAG?" \\\n'
            '      --answer "RAG stands for Retrieval-Augmented Generation." \\\n'
            "      --chunks sample_input/chunks.json\n"
        ),
    )
    parser.add_argument("--query",  required=True, help="The user's query string")
    parser.add_argument("--answer", required=True, help="The LLM-generated answer")
    parser.add_argument(
        "--chunks",
        required=True,
        help="Path to a JSON file containing a list of chunk dicts ({text, similarity_score, ...})",
    )
    parser.add_argument("--heal", action="store_true", help="Activate the self-healing loop")
    args = parser.parse_args()

    # Load chunks from JSON file
    chunks_path = args.chunks
    if not os.path.isfile(chunks_path):
        print(f"[Error] Chunks file not found: {chunks_path}", file=sys.stderr)
        sys.exit(1)

    with open(chunks_path, "r", encoding="utf-8") as f:
        try:
            chunks = json.load(f)
        except json.JSONDecodeError as e:
            print(f"[Error] Invalid JSON in chunks file: {e}", file=sys.stderr)
            sys.exit(1)

    if not isinstance(chunks, list):
        print("[Error] Chunks file must contain a JSON array.", file=sys.stderr)
        sys.exit(1)

    # Windows consoles default to a codepage without the box characters.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        report = _run(args, chunks)
    except (JudgeError, OSError) as e:
        print(f"[Error] Audit not completed: {e}", file=sys.stderr)
        sys.exit(1)

    # Print formatted summary
    _print_report(report)


def _run(args, chunks) -> dict:
    # Run audit or healing loop
    if args.heal:
        from healer import run_healing_loop
        report = run_healing_loop(query=args.query, answer=args.answer, chunks=chunks)
        history = report.get("healing_history", [])
        if history:
            print(f"\n{_YELLOW}{_BOLD}🛠️  Healing History:{_RESET}")
            for step in history:
                print(f"   [Iter {step['iteration']}] Trust: {step['trust_before']:.2f} → Action: {step['action']}")
    else:
        report = audit(query=args.query, answer=args.answer, chunks=chunks)
    return report


if __name__ == "__main__":
    main()
