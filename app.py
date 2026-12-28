"""
app.py — Module 5: Streamlit UI
A single-page Streamlit app to interactively run the Context Police audit
and self-healing loop.
"""

import html
import json
import streamlit as st

from context_police import audit
from healer import run_healing_loop
from judge import JudgeError

st.set_page_config(
    page_title="Context Police — RAG Auditor",
    page_icon="🚨",
    layout="wide",
)

# Inject custom CSS for styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
    }
    .metric-card {
        background: #1e1e2e;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #333;
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-value-green { color: #4caf50; font-size: 3rem; font-weight: bold; }
    .metric-value-yellow { color: #ffeb3b; font-size: 3rem; font-weight: bold; }
    .metric-value-red { color: #f44336; font-size: 3rem; font-weight: bold; }
    
    .chunk-card-green {
        background: rgba(76, 175, 80, 0.1);
        border-left: 4px solid #4caf50;
        padding: 10px 15px;
        margin-bottom: 10px;
        border-radius: 4px;
    }
    .chunk-card-red {
        background: rgba(244, 67, 54, 0.1);
        border-left: 4px solid #f44336;
        padding: 10px 15px;
        margin-bottom: 10px;
        border-radius: 4px;
    }
    
    .sentence-hallucinated {
        background-color: rgba(244, 67, 54, 0.2);
        padding: 2px 4px;
        border-radius: 4px;
        border-bottom: 2px solid #f44336;
        cursor: help;
    }
    .sentence-supported {
        padding: 2px 4px;
    }
    
    /* Healing Timeline */
    .timeline-item {
        border-left: 2px solid #1a73e8;
        padding-left: 15px;
        margin-bottom: 15px;
        position: relative;
    }
    .timeline-item::before {
        content: '';
        position: absolute;
        width: 10px;
        height: 10px;
        background: #1a73e8;
        border-radius: 50%;
        left: -6px;
        top: 5px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("🚨 Context Police")
    st.caption("RAG Auditing & Healing Framework")
    
    st.divider()
    
    st.header("Input Data")
    
    query = st.text_area("User Query", value="What is RAG?")
    answer = st.text_area(
        "LLM Answer", 
        value="RAG stands for Retrieval-Augmented Generation. It uses a vector database to generate images.",
        height=150
    )
    
    chunks_file = st.file_uploader("Chunks JSON File", type=["json"])
    
    st.divider()
    
    auto_heal = st.toggle("🛠️ Auto-Heal", value=False, help="Automatically fix the answer/query if trust score is below 0.75")
    
    run_btn = st.button("🔍 Run Audit", width="stretch", type="primary")

# Main content area
if run_btn:
    if not query or not answer or not chunks_file:
        st.error("Please provide Query, Answer, and Chunks file.")
    else:
        try:
            chunks = json.load(chunks_file)
        except Exception as e:
            st.error(f"Failed to parse chunks JSON: {e}")
            st.stop()

        with st.spinner("Running Audit..."):
            try:
                report = (run_healing_loop if auto_heal else audit)(query, answer, chunks)
            except (JudgeError, OSError) as e:
                st.error(f"Audit not completed, so there is no score: {e}")
                st.stop()
                
        scores = report["scores"]
        trust = scores["trust_score"]
        
        # Color classes
        if trust >= 0.75:
            trust_class = "metric-value-green"
        elif trust >= 0.5:
            trust_class = "metric-value-yellow"
        else:
            trust_class = "metric-value-red"

        # If healing occurred, show timeline
        history = report.get("healing_history", [])
        if history:
            with st.expander("🛠️ Healing Timeline", expanded=True):
                for step in history:
                    st.markdown(
                        f"""
                        <div class="timeline-item">
                            <strong>Iteration {step['iteration']}</strong><br>
                            Trust Score: {step['trust_before']:.2f} → {step['trust_after'] if step['trust_after'] is not None else 'n/a'}<br><em>{html.escape(step['action'])}</em>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>Trust Score</h3>
                    <div class="{trust_class}">{trust:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.subheader("Sub-scores")
            st.progress(scores["relevance_score"], text=f"Relevance: {scores['relevance_score']:.2f}")
            st.progress(scores["hallucination_score"], text=f"Grounded sentences: {scores['hallucination_score']:.2f}")
            st.progress(scores["coverage_score"], text=f"Coverage: {scores['coverage_score']:.2f}")
            
            # Coverage Gaps
            gaps = report.get("coverage_detail", {}).get("missing_topics", [])
            if gaps:
                st.subheader("📭 Coverage Gaps")
                for g in gaps:
                    st.markdown(f"- {g}")
                    
            st.divider()
            
            # Download
            report_str = json.dumps(report, indent=2)
            st.download_button(
                "📥 Download JSON Report",
                data=report_str,
                file_name="audit_report.json",
                mime="application/json",
                width="stretch"
            )

        with col2:
            st.subheader("Answer Evaluation")
            hal_detail = report.get("hallucination_detail", {})
            
            # Highlight hallucinated sentences
            annotated_answer = ""
            reasons = []
            
            for idx_str, details in hal_detail.items():
                sent = details.get("sentence", "")
                if not sent:
                    continue
                    
                if details.get("supported", True):
                    annotated_answer += f'<span class="sentence-supported">{html.escape(sent)} </span>'
                else:
                    annotated_answer += f'<span class="sentence-hallucinated" title="{html.escape(details.get("reason", ""))}">{html.escape(sent)} </span>'
                    reasons.append((sent, details.get("reason", "")))
                    
            st.markdown(f"<div>{annotated_answer}</div><br>", unsafe_allow_html=True)
            
            if reasons:
                with st.expander("View Hallucination Reasons", expanded=True):
                    for sent, reason in reasons:
                        st.markdown(f"**Sentence**: {sent}\n\n**Reason**: {reason}")
                        st.markdown("---")

            st.subheader("Retrieved Chunks")
            rel_detail = report.get("relevance_detail", {})
            
            for i, chunk in enumerate(report["chunks"]):
                rel_score = rel_detail.get(str(i), 0.0)
                card_class = "chunk-card-green" if rel_score >= 0.6 else "chunk-card-red"
                
                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <strong>Chunk {i}</strong> (Relevance: {rel_score:.2f})<br>
                        <em>{html.escape(chunk.get('text', ''))}</em>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
else:
    st.info("Upload chunks and click Run Audit to begin.")
