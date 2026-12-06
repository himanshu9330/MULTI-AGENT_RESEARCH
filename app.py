import streamlit as st
import streamlit.components.v1 as components
import re
import time
import os
import openai
from pipeline import run_research_pipeline
from pdf_export import build_pdf

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind · AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #e8e4dc;
}

.stApp {
    background: #0a0a0f;
    background-image:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(255,140,50,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 110%, rgba(255,80,30,0.08) 0%, transparent 55%);
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem; max-width: 1200px; }

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 3.5rem 0 2.5rem;
    position: relative;
}
.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #ff8c32;
    margin-bottom: 1rem;
    opacity: 0.9;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.8rem, 6vw, 5rem);
    font-weight: 800;
    line-height: 1.0;
    letter-spacing: -0.03em;
    color: #f0ebe0;
    margin: 0 0 1rem;
}
.hero h1 span {
    color: #ff8c32;
}
.hero-sub {
    font-size: 1.05rem;
    font-weight: 300;
    color: #a09890;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.65;
}

/* ── Divider ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,140,50,0.3), transparent);
    margin: 2rem 0;
}

/* ── Input card & Streamlit form ── */
div[data-testid="stForm"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,140,50,0.2) !important;
    border-radius: 16px !important;
    padding: 1.8rem 2rem !important;
    margin-bottom: 1.2rem !important;
    backdrop-filter: blur(10px) !important;
}

/* ── Streamlit input overrides (compatible with all modern Streamlit versions) ── */
div[data-testid="stTextInput"] input,
div[data-testid="stTextInputRootElement"] input,
.stTextInput input {
    background: rgba(20, 20, 28, 0.85) !important;
    background-color: rgba(20, 20, 28, 0.85) !important;
    border: 1px solid rgba(255,140,50,0.3) !important;
    border-radius: 10px !important;
    color: #f0ebe0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1rem !important;
    padding: 0.75rem 1rem !important;
    caret-color: #ff8c32 !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}

div[data-testid="stTextInput"] div[data-baseweb="input"],
div[data-testid="stTextInputRootElement"] {
    background: rgba(20, 20, 28, 0.85) !important;
    background-color: rgba(20, 20, 28, 0.85) !important;
    border: 1px solid rgba(255,140,50,0.3) !important;
    border-radius: 10px !important;
}

div[data-testid="stTextInput"] input:focus,
div[data-testid="stTextInputRootElement"]:focus-within {
    border-color: #ff8c32 !important;
    box-shadow: 0 0 0 3px rgba(255,140,50,0.25) !important;
    color: #ffffff !important;
    outline: none !important;
}

div[data-testid="stTextInput"] input::placeholder {
    color: #8a8278 !important;
    opacity: 0.85 !important;
}

div[data-testid="stTextInput"] label,
.stTextInput label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: #ff8c32 !important;
    font-weight: 500 !important;
}

/* ── Primary Submit Button (Only inside the form) ── */
div[data-testid="stForm"] button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #ff8c32 0%, #ff5a1a 100%) !important;
    color: #0a0a0f !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.04em !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2.2rem !important;
    cursor: pointer !important;
    transition: transform 0.15s, box-shadow 0.15s, opacity 0.15s !important;
    box-shadow: 0 4px 20px rgba(255,140,50,0.3) !important;
    width: 100% !important;
}

div[data-testid="stForm"] button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(255,140,50,0.45) !important;
    opacity: 0.95 !important;
}

div[data-testid="stForm"] button:active,
div[data-testid="stFormSubmitButton"] > button:active {
    transform: translateY(0) !important;
}

/* ── Suggestion Chip Buttons (Outside the form) ── */
.stButton > button {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,140,50,0.2) !important;
    border-radius: 20px !important;
    color: #d0c8be !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.78rem !important;
    padding: 0.35rem 0.75rem !important;
    box-shadow: none !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    background: rgba(255,140,50,0.15) !important;
    border-color: #ff8c32 !important;
    color: #ff8c32 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 2px 10px rgba(255,140,50,0.2) !important;
}

/* ── Pipeline step cards ── */
.step-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.2rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.3s;
}
.step-card.active {
    border-color: rgba(255,140,50,0.4);
    background: rgba(255,140,50,0.04);
}
.step-card.done {
    border-color: rgba(80,200,120,0.3);
    background: rgba(80,200,120,0.03);
}
.step-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    border-radius: 14px 0 0 14px;
    background: rgba(255,255,255,0.05);
    transition: background 0.3s;
}
.step-card.active::before { background: #ff8c32; }
.step-card.done::before   { background: #50c878; }

.step-header {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 0.3rem;
}
.step-num {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.15em;
    color: #ff8c32;
    opacity: 0.7;
}
.step-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.95rem;
    font-weight: 700;
    color: #f0ebe0;
}
.step-status {
    margin-left: auto;
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
}
.status-waiting  { color: #555; }
.status-running  { color: #ff8c32; }
.status-done     { color: #50c878; }

/* ── Result panels ── */
.result-panel {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.8rem 2rem;
    margin-top: 1rem;
    margin-bottom: 1.5rem;
}
.result-panel-title {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #ff8c32;
    margin-bottom: 1rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid rgba(255,140,50,0.15);
}
.result-content {
    font-size: 0.92rem;
    line-height: 1.8;
    color: #cdc8bf;
    white-space: pre-wrap;
    font-family: 'DM Sans', sans-serif;
}

/* ── Report & feedback panels ── */
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,140,50,0.28);
    border-left: 4px solid #ff8c32;
    border-radius: 16px;
    padding: 2rem 2.4rem;
    margin-top: 1rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.25);
}
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(80,200,120,0.28);
    border-left: 4px solid #50c878;
    border-radius: 16px;
    padding: 2rem 2.4rem;
    margin-top: 1rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.25);
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) h1,
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) h2,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) h1,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) h2 {
    color: #fff6ec;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    padding-bottom: 0.45rem;
    margin-top: 1.4rem;
    margin-bottom: 0.8rem;
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) h3,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) h3 {
    color: #ffb36b;
    margin-top: 1.1rem;
    margin-bottom: 0.5rem;
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) p,
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) li,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) p,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) li {
    color: #e2ddd5;
    line-height: 1.78;
    font-size: 0.98rem;
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) strong,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) strong {
    color: #ffffff;
    font-weight: 600;
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) code,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) code {
    background: rgba(255,140,50,0.14);
    color: #ffb870;
    padding: 0.15rem 0.4rem;
    border-radius: 5px;
    font-size: 0.88em;
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) blockquote,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) blockquote {
    border-left: 3px solid #ff8c32;
    background: rgba(255,140,50,0.06);
    padding: 0.6rem 1rem;
    border-radius: 0 8px 8px 0;
    color: #dfd9cf;
    margin: 0.9rem 0;
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) a,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) a {
    color: #ff9d4d;
    text-decoration: underline;
    text-underline-offset: 3px;
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) table,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) table {
    width: 100%;
    border-collapse: collapse;
    margin: 1rem 0;
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) th,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) th {
    background: rgba(255,140,50,0.12);
    color: #fff6ec;
    text-align: left;
    padding: 0.6rem 0.8rem;
    border: 1px solid rgba(255,255,255,0.1);
}
div[data-testid="stVerticalBlock"]:has(> div .report-panel-marker) td,
div[data-testid="stVerticalBlock"]:has(> div .feedback-panel-marker) td {
    padding: 0.55rem 0.8rem;
    border: 1px solid rgba(255,255,255,0.08);
    color: #dcd6cc;
}
.panel-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 1.2rem;
    padding-bottom: 0.7rem;
}
.panel-label.orange {
    color: #ff8c32;
    border-bottom: 1px solid rgba(255,140,50,0.15);
}
.panel-label.green {
    color: #50c878;
    border-bottom: 1px solid rgba(80,200,120,0.15);
}

/* ── Progress text ── */
.stSpinner > div { color: #ff8c32 !important; }

/* ── Expander ── */
details summary {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    color: #a09890 !important;
    letter-spacing: 0.1em !important;
    cursor: pointer;
}

/* ── Section heading ── */
.section-heading {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #f0ebe0;
    margin: 2rem 0 1rem;
}

/* ── Toast-style notice ── */
.notice {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #605850;
    text-align: center;
    margin-top: 3rem;
    letter-spacing: 0.08em;
}
</style>
""", unsafe_allow_html=True)


# ── Helper: render a step card ────────────────────────────────────────────────
def step_card(num: str, title: str, state: str, desc: str = ""):
    status_map = {
        "waiting": ("WAITING", "status-waiting"),
        "running": ("● RUNNING", "status-running"),
        "done":    ("✓ DONE",   "status-done"),
    }
    label, cls = status_map.get(state, ("", ""))
    card_cls = {"running": "active", "done": "done"}.get(state, "")
    st.markdown(f"""
    <div class="step-card {card_cls}">
        <div class="step-header">
            <span class="step-num">{num}</span>
            <span class="step-title">{title}</span>
            <span class="step-status {cls}">{label}</span>
        </div>
        {"<div style='font-size:0.82rem;color:#706860;margin-top:0.3rem;'>"+desc+"</div>" if desc else ""}
    </div>
    """, unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
for key in ("results", "running", "done"):
    if key not in st.session_state:
        st.session_state[key] = {} if key == "results" else False


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Multi-Agent AI System</div>
    <h1>Research<span>Mind</span></h1>
    <p class="hero-sub">
        Four specialized AI agents collaborate — searching, scraping, writing,
        and critiquing — to deliver a polished research report on any topic.
    </p>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)


# ── Layout: input left, pipeline right ───────────────────────────────────────
col_input, col_spacer, col_pipeline = st.columns([5, 0.5, 4])

with col_input:
    with st.form("research_form", border=False):
        topic = st.text_input(
            "Research Topic",
            placeholder="e.g. Quantum computing breakthroughs in 2025",
            key="topic_input",
            label_visibility="visible",
        )
        run_btn = st.form_submit_button("⚡  Run Research Pipeline", use_container_width=True)

    # Example suggestion chips
    st.markdown("""
    <div style="font-family:'DM Mono',monospace;font-size:0.68rem;color:#ff8c32;letter-spacing:0.12em;margin-top:0.6rem;margin-bottom:0.4rem;">QUICK SUGGESTIONS →</div>
    """, unsafe_allow_html=True)
    chip_cols = st.columns(3)
    examples = ["LLM agents 2025", "CRISPR gene editing", "Fusion energy progress"]

    def _set_topic(value: str):
        st.session_state.topic_input = value

    for i, ex in enumerate(examples):
        with chip_cols[i]:
            st.button(
                ex,
                key=f"chip_{i}",
                use_container_width=True,
                on_click=_set_topic,
                args=(ex,),
            )

with col_pipeline:
    st.markdown('<div class="section-heading">Pipeline</div>', unsafe_allow_html=True)

    r = st.session_state.results
    done = st.session_state.done

    def s(step):
        if not r:
            return "waiting"
        steps = ["search", "reader", "writer", "critic"]
        idx = steps.index(step)
        completed = list(r.keys())
        # figure out which steps are done
        if step in r:
            return "done"
        # which step is running now (first not in r)
        if st.session_state.running:
            for i, k in enumerate(steps):
                if k not in r:
                    return "running" if k == step else "waiting"
        return "waiting"

    step_card("01", "Search Agent",  s("search"), "Gathers recent web information")
    step_card("02", "Reader Agent",  s("reader"), "Scrapes & extracts deep content")
    step_card("03", "Writer Chain",  s("writer"), "Drafts the full research report")
    step_card("04", "Critic Chain",  s("critic"), "Reviews & scores the report")


# ── Run pipeline ──────────────────────────────────────────────────────────────
if run_btn:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        st.session_state.results = {}
        st.session_state.active_topic = topic.strip()
        st.session_state.running = True
        st.session_state.done = False
        st.rerun()

if st.session_state.running and not st.session_state.done:
    try:
        results = {}
        topic_val = st.session_state.get("active_topic") or st.session_state.get("topic_input", "")
        progress_steps = []
        progress_state = {"writer_count": 0}
        progress_placeholder = st.empty()

        def on_progress(stage: str, payload):
            results[stage] = payload
            if stage == "writer":
                progress_state["writer_count"] += 1
                label = "Draft" if progress_state["writer_count"] == 1 else f"Revision {progress_state['writer_count'] - 1}"
                progress_steps.append(label)
            elif stage == "critic":
                score = payload.get("score", "?") if isinstance(payload, dict) else "?"
                progress_steps.append(f"Critic {score}/10")
            if progress_steps:
                progress_placeholder.info("🔄 **Progress:** " + " → ".join(progress_steps))
            st.session_state.results = dict(results)

        with st.spinner("🔬  Running research pipeline…"):
            pipeline_output = run_research_pipeline(
                topic_val,
                on_progress=on_progress,
                max_iterations=2,
                threshold=7.5,
            )

        st.session_state.results = {
            "search": pipeline_output["search_results"],
            "reader": pipeline_output["scraped_content"],
            "writer": pipeline_output["final_report"],
            "final_report": pipeline_output["final_report"],
            "critic": pipeline_output["critiques"][-1] if pipeline_output["critiques"] else "",
            "critiques": pipeline_output["critiques"],
            "scores": pipeline_output["scores"],
            "final_score": pipeline_output["final_score"],
            "stop_reason": pipeline_output["stop_reason"],
            "progress_trail": " → ".join(progress_steps),
        }
        st.session_state.running = False
        st.session_state.done = True
        st.rerun()

    except openai.NotFoundError as e:
        st.session_state.running = False
        st.session_state.done = False
        configured_model = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")
        st.error(
            f"❌ **OpenRouter Model Not Found (Error 404)**\n\n"
            f"The model `{configured_model}` does not exist or your OpenRouter API key does not have access to it.\n\n"
            f"**Error Details:**\n`{e}`\n\n"
            f"💡 **How to Fix:**\n"
            f"Update the `OPENROUTER_MODEL` setting in your `.env` file to a supported OpenRouter model (e.g. `deepseek/deepseek-chat`), then restart the application."
        )
    except openai.OpenAIError as e:
        st.session_state.running = False
        st.session_state.done = False
        st.error(
            f"❌ **OpenRouter API Error**\n\n"
            f"**Details:** `{e}`\n\n"
            f"💡 **How to Fix:** Please verify your `OPENROUTER_API_KEY` in `.env` and check your OpenRouter API limits."
        )
    except Exception as e:
        st.session_state.running = False
        st.session_state.done = False
        err_msg = str(e)
        if "model_not_found" in err_msg or "does not exist or you do not have access" in err_msg:
            configured_model = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")
            st.error(
                f"❌ **OpenRouter Model Not Found (Error 404)**\n\n"
                f"The model `{configured_model}` does not exist or your OpenRouter API key does not have access to it.\n\n"
                f"**Error Details:**\n`{err_msg}`\n\n"
                f"💡 **How to Fix:**\n"
                f"Update `OPENROUTER_MODEL` in your `.env` file to a supported OpenRouter model (e.g. `deepseek/deepseek-chat`)."
            )
        else:
            st.error(f"❌ **Pipeline Execution Error**: {err_msg}")


def _render_report_with_mermaid(markdown_text: str):
    """Render Markdown report, converting ```mermaid blocks into live Mermaid diagrams."""
    parts = re.split(r"(```mermaid\s*\n.*?```)", markdown_text or "", flags=re.DOTALL | re.IGNORECASE)
    for part in parts:
        if not part:
            continue
        match = re.match(r"^```mermaid\s*\n(.*?)```$", part.strip(), flags=re.DOTALL | re.IGNORECASE)
        if match:
            diagram_code = match.group(1).strip()
            html = f"""
            <div style="background:#141720;border:1px solid rgba(255,140,50,0.22);border-radius:12px;padding:16px;overflow-x:auto;">
                <pre class="mermaid" style="margin:0;text-align:center;">{diagram_code}</pre>
            </div>
            <script type="module">
                import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
                mermaid.initialize({{ startOnLoad: true, theme: 'dark' }});
            </script>
            """
            components.html(html, height=420, scrolling=True)
        else:
            st.markdown(part)


# ── Results display ───────────────────────────────────────────────────────────
r = st.session_state.results

if r:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Results</div>', unsafe_allow_html=True)

    score_trail = " → ".join(str(s) for s in r.get("scores", [])) or r.get("progress_trail", "")
    final_score = r.get("final_score")
    stop_reason = r.get("stop_reason")

    if stop_reason == "threshold_met":
        st.success(
            f"✅ **Quality threshold met!** Critic Score: **{final_score}/10** | "
            f"Score trail: **{score_trail}**. No further improvement was needed."
        )
    elif stop_reason == "max_iterations_reached":
        st.warning(
            f"⚠️ **Maximum 2 improvement rounds reached.** Best score: **{final_score}/10** | "
            f"Score trail: **{score_trail}**"
        )
    elif r.get("progress_trail"):
        st.info(f"🔄 **Iteration Progress:** {r['progress_trail']}")

    # Raw outputs in expanders
    if "search" in r:
        with st.expander("🔍 Search Results (raw)", expanded=False):
            st.markdown(f'<div class="result-panel"><div class="result-panel-title">Search Agent Output</div>'
                        f'<div class="result-content">{r["search"]}</div></div>', unsafe_allow_html=True)

    if "reader" in r:
        with st.expander("📄 Scraped Content (raw)", expanded=False):
            st.markdown(f'<div class="result-panel"><div class="result-panel-title">Reader Agent Output</div>'
                        f'<div class="result-content">{r["reader"]}</div></div>', unsafe_allow_html=True)

    # Final report
    final_report = r.get("final_report") or r.get("writer")
    if final_report:
        with st.container():
            st.markdown(
                '<div class="report-panel-marker"></div>'
                '<div class="panel-label orange">📝 Final Research Report</div>',
                unsafe_allow_html=True,
            )
            _render_report_with_mermaid(final_report)

        # Download
        col_pdf, col_md = st.columns(2)
        timestamp_str = int(time.time())
        with col_md:
            st.download_button(
                label="Download Report (.md)",
                data=final_report,
                file_name=f"research_report_{timestamp_str}.md",
                mime="text/markdown",
            )
        with col_pdf:
            report_title = st.session_state.get("active_topic") or st.session_state.get("topic_input", "Research Report")
            pdf_cache_key = (report_title, r.get("final_score"), hash(final_report))
            try:
                if st.session_state.get("pdf_cache_key") != pdf_cache_key:
                    st.session_state.pdf_bytes = build_pdf(
                        report_md=final_report,
                        title=report_title,
                        score=r.get("final_score"),
                    )
                    st.session_state.pdf_cache_key = pdf_cache_key
                st.download_button(
                    label="Download Report (.pdf)",
                    data=st.session_state.pdf_bytes,
                    file_name=f"research_report_{timestamp_str}.pdf",
                    mime="application/pdf",
                )
            except Exception as pdf_err:
                st.warning(f"⚠️ Could not generate PDF: {pdf_err}")

    # Critic rounds history
    if r.get("critiques"):
        with st.expander("🔁 Critic Rounds", expanded=False):
            for idx, c in enumerate(r["critiques"], start=1):
                if isinstance(c, dict):
                    st.markdown(f"**Round {idx} — Score: `{c.get('score', 'N/A')}/10`**")
                    must_fix = c.get("must_fix", [])
                    if must_fix:
                        for item in must_fix:
                            st.markdown(f"- **{item.get('section', '')}**: {item.get('problem', '')} → *Fix:* {item.get('fix', '')}")
                    else:
                        st.markdown("- No `must_fix` items.")
                else:
                    st.markdown(f"**Round {idx}:** {c}")

    # Critic feedback
    if "critic" in r:
        with st.container():
            st.markdown(
                '<div class="feedback-panel-marker"></div>'
                '<div class="panel-label green">🧐 Critic Feedback</div>',
                unsafe_allow_html=True,
            )
            critic_val = r["critic"]
            if isinstance(critic_val, dict):
                st.markdown(f"**Score:** `{critic_val.get('score', 'N/A')}/10` — {critic_val.get('verdict', '')}")
                criteria = critic_val.get("criteria", {})
                if criteria:
                    cols = st.columns(len(criteria))
                    for col, (k, v) in zip(cols, criteria.items()):
                        col.metric(k.replace("_", " ").title(), f"{v}/10")
                if critic_val.get("must_fix"):
                    st.markdown("**Must Fix:**")
                    for item in critic_val["must_fix"]:
                        st.markdown(f"- **{item.get('section', '')}**: {item.get('problem', '')} → *Fix:* {item.get('fix', '')}")
                if critic_val.get("missing_content"):
                    st.markdown("**Missing Content:**")
                    for item in critic_val["missing_content"]:
                        st.markdown(f"- {item}")
                if critic_val.get("irrelevant_content"):
                    st.markdown("**Irrelevant Content:**")
                    for item in critic_val["irrelevant_content"]:
                        st.markdown(f"- {item}")
                if critic_val.get("diagram_feedback"):
                    st.markdown("**Diagram Feedback:**")
                    for item in critic_val["diagram_feedback"]:
                        st.markdown(f"- {item}")
            else:
                st.markdown(critic_val)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="notice">
    ResearchMind · Powered by LangChain multi-agent pipeline · Built with Streamlit
</div>
""", unsafe_allow_html=True)