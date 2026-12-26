"""Parkhi — Judge talent, not keywords.

Five end-to-end HR automation modules:
1. Job Description Evaluation & Enhancement
2. CV Ranking, Match Analysis, Screening Questions & Safe Emailing
3. First-Round Interview Video/Audio Evaluation (native Gemini multimodal)
4. AI Resume Search Chatbot (cached FAISS + Gemini RAG)
5. Resume Score & Enhancements (0-100 structured evaluation)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from streamlit_option_menu import option_menu

from doc_loader import (
    SUPPORTED_EXTENSIONS,
    chunk_documents,
    load_uploaded_files,
)
from email_service import build_shortlist_html, send_shortlist_email
from gemini_service import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    RESUME_FIELDS,
    GeminiHRService,
)

# ---------------------------------------------------------------------------
# Paths & Environment Setup
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
for env_candidate in (ROOT_DIR / ".env", APP_DIR / ".env"):
    if env_candidate.exists():
        load_dotenv(env_candidate, override=False)

OUTPUT_ENHANCED_PATH = APP_DIR / "output.txt"
OUTPUT_ORIGINAL_PATH = APP_DIR / "output_org.txt"

MENU_OPTIONS = [
    "Job Description evaluation",
    "CV Ranking, Screening Questions & Email",
    "First-Round Interview & Evaluation",
    "AI Resume Chatbot",
    "Resume Score & Enhancements",
]

UPLOAD_TYPES = [ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS]

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
ICON_PATH = APP_DIR / "assets" / "parkhi_icon.png"
st.set_page_config(
    page_title="Parkhi",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "💎",
    layout="wide",
)

st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .metric-card {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .skill-chip-ok {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 999px;
        padding: 2px 10px;
        margin: 2px 4px 2px 0;
        font-size: 0.85em;
    }
    .skill-chip-miss {
        display: inline-block;
        background: rgba(239, 68, 68, 0.14);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 999px;
        padding: 2px 10px;
        margin: 2px 4px 2px 0;
        font-size: 0.85em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_service(api_key: str, chat_model: str, embed_model: str) -> GeminiHRService:
    """Create a GeminiHRService or stop cleanly with a helpful message."""
    if not api_key or not api_key.strip():
        st.warning("Please enter your **GEMINI_API_KEY** in the sidebar (or set it in `.env`) to continue.")
        st.stop()
    return GeminiHRService(api_key=api_key, chat_model=chat_model, embed_model=embed_model)


def _files_signature(uploaded_files) -> str:
    hasher = hashlib.sha256()
    for f in sorted(uploaded_files or [], key=lambda x: x.name):
        hasher.update(f.name.encode("utf-8"))
        hasher.update(str(f.size).encode("utf-8"))
    return hasher.hexdigest()


def _load_saved_jd(kind: str) -> str:
    state_key = "enhanced_jd" if kind == "enhanced" else "original_jd"
    if st.session_state.get(state_key):
        return st.session_state[state_key]
    path = OUTPUT_ENHANCED_PATH if kind == "enhanced" else OUTPUT_ORIGINAL_PATH
    if path.exists():
        return path.read_text(encoding="utf-8", errors="ignore")
    return ""


def _render_skill_chips(skills: List[str], css_class: str) -> None:
    if not skills:
        st.caption("None identified")
        return
    html = " ".join(f'<span class="{css_class}">{str(s)}</span>' for s in skills)
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    logo_path = APP_DIR / "assets" / "parkhi_logo.png"
    if logo_path.exists():
        st.image(Image.open(logo_path), width="stretch")
    st.title("Parkhi")
    st.caption("Judge talent, not keywords.")

    selected_option = option_menu(
        "Talent Evaluation Suite",
        MENU_OPTIONS,
        icons=["gear", "sort-numeric-up", "camera-video", "robot", "star"],
        menu_icon="file-earmark-person",
        default_index=0,
        styles={
            "container": {"padding": "8px", "background-color": "#1f2328"},
            "icon": {"color": "#f8f9fa", "font-size": "18px"},
            "nav-link": {
                "font-size": "14px",
                "text-align": "left",
                "margin": "2px 0px",
                "color": "#e6edf3",
                "--hover-color": "#30363d",
            },
            "nav-link-selected": {
                "background-color": "#f8f9fa",
                "color": "#1f2328",
                "border-radius": "6px",
            },
        },
    )

    st.divider()
    use_env_key = os.environ.get("USE_ENV_KEY") == "1" and bool(os.environ.get("GEMINI_API_KEY"))
    with st.expander("API & Model Settings", expanded=not use_env_key):
        typed_key = st.text_input(
            "GEMINI_API_KEY",
            type="password",
            help="Never pre-filled in browser for security. Set USE_ENV_KEY=1 in local .env only on a trusted laptop.",
        )
        env_key = os.environ.get("GEMINI_API_KEY", "") if os.environ.get("USE_ENV_KEY") == "1" else ""
        api_key = typed_key.strip() or env_key
        chat_model = st.text_input("Chat / Multimodal Model", value=os.environ.get("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL))
        embed_model = st.text_input("Embedding Model", value=os.environ.get("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL))

        if typed_key.strip():
            st.info("Using API key entered in sidebar")
        elif env_key:
            st.success("Using server-side API key (hidden from browser)")
        else:
            st.warning("No API key set yet")

    st.caption("Privacy tip: avoid uploading real confidential candidate PII on free-tier APIs.")

    if st.button("Reset all", width="stretch"):
        st.session_state.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Module 1: Job Description Evaluation
# ---------------------------------------------------------------------------
def render_jd_evaluation() -> None:
    st.title("Job Description Evaluation & Enhancement")
    st.write("Analyze a draft job description, identify missing details, and generate a polished rewrite.")

    col1, col2 = st.columns([2, 1])
    with col1:
        job_title = st.text_input(
            "Job Title",
            value=st.session_state.get("jd_title", ""),
            placeholder="e.g., Senior Python Backend Engineer",
        )
    with col2:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        run_btn = st.button("Craft Stellar Job Description", type="primary", width="stretch")

    job_description = st.text_area(
        "Job Description",
        value=st.session_state.get("original_jd", ""),
        height=260,
        placeholder="Paste the original job description here...",
    )

    if run_btn:
        if not job_title.strip() or not job_description.strip():
            st.error("Please enter both a Job Title and a Job Description.")
            return
        service = _get_service(api_key, chat_model, embed_model)
        with st.spinner("Evaluating and enhancing job description with Gemini..."):
            try:
                result = service.evaluate_job_description(job_title.strip(), job_description.strip())
            except Exception as exc:
                st.error(f"Gemini API error: {exc}")
                return

        enhanced = str(result.get("enhanced_job_description", "")).strip()
        st.session_state["jd_title"] = job_title.strip()
        st.session_state["original_jd"] = job_description.strip()
        st.session_state["enhanced_jd"] = enhanced
        st.session_state["jd_result"] = result

        # Persist for cross-session reuse in CV Ranking tab
        OUTPUT_ORIGINAL_PATH.write_text(job_description.strip(), encoding="utf-8")
        OUTPUT_ENHANCED_PATH.write_text(enhanced, encoding="utf-8")

    result = st.session_state.get("jd_result")
    if result:
        st.divider()
        score = int(result.get("clarity_score", 0) or 0)
        st.metric("Original JD Clarity Score", f"{score} / 100")
        st.progress(min(max(score, 0), 100) / 100.0)

        left, right = st.columns(2)
        with left:
            st.subheader("Suggested Changes")
            for item in result.get("suggestions", []):
                st.markdown(f"- {item}")
        with right:
            st.subheader("Missing Elements")
            missing = result.get("missing_elements", [])
            if missing:
                for item in missing:
                    st.markdown(f"- {item}")
            else:
                st.caption("No major missing elements detected.")

        st.subheader("Enhanced Job Description")
        enhanced_text = st.session_state.get("enhanced_jd", "")
        st.text_area("Copy or edit enhanced JD", value=enhanced_text, height=280, key="enhanced_jd_view")
        st.download_button(
            "Download Enhanced JD (.txt)",
            data=enhanced_text.encode("utf-8"),
            file_name="enhanced_job_description.txt",
            mime="text/plain",
        )
        st.success("Saved! You can now select **Enhanced Job Description** in the CV Ranking tab.")


# ---------------------------------------------------------------------------
# Module 2: CV Ranking, Screening Questions & Safe Email
# ---------------------------------------------------------------------------
def render_cv_ranking() -> None:
    st.title("Top CV Ranking, Screening Questions & Email")
    st.write("Shortlist top matching resumes using Gemini Embeddings + FAISS, generate tailored questions, and preview emails before sending.")

    uploaded_files = st.file_uploader(
        "Upload Resumes",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, TXT, PPTX, HTML, CSV",
    )

    jd_mode = st.selectbox(
        "Select Job Description Source",
        ["Custom Job Description", "Enhanced Job Description", "Original Job Description"],
    )

    default_jd = ""
    if jd_mode == "Enhanced Job Description":
        default_jd = _load_saved_jd("enhanced")
        if not default_jd:
            st.info("No saved Enhanced JD found yet. Run **Job Description evaluation** first or paste one below.")
    elif jd_mode == "Original Job Description":
        default_jd = _load_saved_jd("original")
        if not default_jd:
            st.info("No saved Original JD found yet. Run **Job Description evaluation** first or paste one below.")

    job_description = st.text_area(
        "Job Description",
        value=default_jd,
        height=220,
        placeholder="Paste the job description here...",
    )

    max_k = max(len(uploaded_files or []), 1)
    top_n = st.number_input(
        "Number of top candidates to analyze",
        min_value=1,
        max_value=max(max_k, 50),
        value=min(3, max_k),
        step=1,
    )

    if st.button("Run CV Ranking", type="primary"):
        if not uploaded_files:
            st.error("Please upload at least one resume.")
            return
        if not job_description.strip():
            st.error("Please enter or select a Job Description.")
            return

        service = _get_service(api_key, chat_model, embed_model)
        docs, warnings = load_uploaded_files(uploaded_files)
        for w in warnings:
            st.warning(w)
        if not docs:
            st.error("No readable resume text was extracted from the uploaded files.")
            return

        with st.spinner(f"Embedding {len(docs)} resume(s) and ranking against JD..."):
            try:
                index, _ = service.build_faiss_index([d.text for d in docs])
                hits = service.search_faiss(index, job_description.strip(), int(top_n))
            except Exception as exc:
                st.error(f"Embedding / ranking error: {exc}")
                return

        ranked_results = []
        progress = st.progress(0.0, text="Analyzing shortlisted candidates...")
        for i, (doc_idx, sim_score) in enumerate(hits):
            doc = docs[doc_idx]
            progress.progress(
                (i) / max(len(hits), 1),
                text=f"Analyzing {i + 1}/{len(hits)}: {doc.filename}",
            )
            try:
                analysis = service.analyze_resume_for_jd(
                    filename=doc.filename,
                    resume_text=doc.text,
                    job_description=job_description.strip(),
                )
            except Exception as exc:
                st.error(f"Failed analyzing `{doc.filename}`: {exc}")
                continue

            ranked_results.append(
                {
                    "filename": doc.filename,
                    "similarity_score": round(sim_score * 100, 1),
                    "analysis": analysis,
                }
            )
            # Gentle pacing for free-tier RPM limits
            if i < len(hits) - 1:
                time.sleep(1.0)

        progress.progress(1.0, text="Done!")
        ranked_results.sort(
            key=lambda x: (int(x["analysis"].get("match_score", 0) or 0), x["similarity_score"]),
            reverse=True,
        )
        st.session_state["cv_ranking_results"] = ranked_results

    ranked_results = st.session_state.get("cv_ranking_results")
    if not ranked_results:
        return

    st.divider()
    st.subheader(f"Shortlisted Candidates ({len(ranked_results)})")

    rows = []
    for rank, item in enumerate(ranked_results, start=1):
        analysis = item["analysis"]
        profile = analysis.get("profile", {})
        match_score = int(analysis.get("match_score", 0) or 0)
        hr_qs = analysis.get("hr_questions", [])
        tech_qs = analysis.get("technical_questions", [])
        questions_text = (
            "HR Questions:\n"
            + "\n".join(f"{idx}. {q}" for idx, q in enumerate(hr_qs, 1))
            + "\n\nTechnical Questions:\n"
            + "\n".join(f"{idx}. {q}" for idx, q in enumerate(tech_qs, 1))
        )

        row = {"Rank": rank, "Source": item["filename"], "Match Score": match_score, "Embedding Sim %": item["similarity_score"]}
        for field in RESUME_FIELDS:
            row[field] = profile.get(field, "")
        row["Matched Skills"] = ", ".join(analysis.get("matched_skills", []))
        row["Missing Skills"] = ", ".join(analysis.get("missing_skills", []))
        row["Questions"] = questions_text
        rows.append(row)

        candidate_label = profile.get("Name") or item["filename"]
        with st.expander(f"Rank #{rank} — {candidate_label} | Match Score: {match_score}/100", expanded=(rank == 1)):
            c1, c2, c3 = st.columns(3)
            c1.metric("LLM Match Score", f"{match_score} / 100")
            c2.metric("Vector Similarity", f"{item['similarity_score']}%")
            c3.metric("Experience", profile.get("Number of Years of Experience") or "N/A")

            st.write(analysis.get("match_summary", ""))

            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("**Matched Skills**")
                _render_skill_chips(analysis.get("matched_skills", []), "skill-chip-ok")
            with sc2:
                st.markdown("**Missing Skills**")
                _render_skill_chips(analysis.get("missing_skills", []), "skill-chip-miss")

            st.markdown("**Extracted Candidate Profile**")
            st.json(profile)

            st.markdown("**Screening Questions**")
            st.text(questions_text)
            st.download_button(
                f"Download Questions ({candidate_label})",
                data=questions_text.encode("utf-8"),
                file_name=f"questions_{Path(item['filename']).stem}.txt",
                mime="text/plain",
                key=f"dl_q_{rank}_{item['filename']}",
            )

    df = pd.DataFrame(rows)
    st.subheader("Summary Table")
    display_cols = ["Rank", "Name", "Email", "Match Score", "Embedding Sim %", "Number of Years of Experience", "Source"]
    st.dataframe(df[[c for c in display_cols if c in df.columns]], width="stretch")

    csv_buffer = BytesIO()
    df.to_csv(csv_buffer, index=False)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.download_button(
        "Download Ranked Candidates CSV",
        data=csv_buffer.getvalue(),
        file_name=f"resume_rank_data_{timestamp}.csv",
        mime="text/csv",
    )

    # Safe Email Preview & Sending
    st.divider()
    st.subheader("Send Shortlist Emails (Preview & Confirm)")
    em_col1, em_col2 = st.columns(2)
    with em_col1:
        typed_smtp_email = st.text_input(
            "Sender Gmail",
            help="Never pre-filled in browser for security.",
        )
        email_subject = st.text_input("Email Subject", value="Congratulations! You have been shortlisted")
    with em_col2:
        typed_smtp_password = st.text_input(
            "Gmail App Password",
            type="password",
            help="Use a 16-character Gmail App Password, never your normal password.",
        )
        role_title = st.text_input("Role Title (optional)", value=st.session_state.get("jd_title", ""))

    use_env_smtp = os.environ.get("USE_ENV_SMTP") == "1"
    smtp_email = typed_smtp_email.strip() or (os.environ.get("SMTP_EMAIL", "") if use_env_smtp else "")
    smtp_password = typed_smtp_password.strip() or (os.environ.get("SMTP_APP_PASSWORD", "") if use_env_smtp else "")

    valid_recipients = df[df["Email"].astype(str).str.contains("@", na=False)]
    if valid_recipients.empty:
        st.info("No valid email addresses were detected in the shortlisted resumes.")
        return

    selected_emails = st.multiselect(
        "Select recipients to email",
        options=valid_recipients["Email"].tolist(),
        default=valid_recipients["Email"].tolist(),
    )

    if selected_emails:
        sample_row = valid_recipients[valid_recipients["Email"] == selected_emails[0]].iloc[0]
        with st.expander("Preview Email HTML"):
            st.components.v1.html(
                build_shortlist_html(str(sample_row["Name"]), role_title=role_title),
                height=200,
                scrolling=True,
            )

    if st.button("Send Selected Shortlist Emails"):
        if not smtp_email or not smtp_password:
            st.error("Please enter Sender Gmail and Gmail App Password above (never pre-filled for security).")
            return
        to_send = valid_recipients[valid_recipients["Email"].isin(selected_emails)]
        for _, row in to_send.iterrows():
            ok, msg = send_shortlist_email(
                sender_email=smtp_email.strip(),
                app_password=smtp_password.strip(),
                recipient_email=str(row["Email"]).strip(),
                candidate_name=str(row["Name"]).strip(),
                subject=email_subject.strip(),
                role_title=role_title.strip(),
            )
            if ok:
                st.success(msg)
            else:
                st.error(msg)


# ---------------------------------------------------------------------------
# Module 3: First-Round Interview & Evaluation
# ---------------------------------------------------------------------------
def render_interview_eval() -> None:
    st.title("Decode Interview Performance")
    st.write("Upload interview recordings — Gemini transcribes and evaluates answers natively (no local Whisper or ffmpeg required!).")

    uploaded_media = st.file_uploader(
        "Upload Interview Video / Audio",
        type=["mp4", "mp3", "wav", "m4a", "mov", "webm"],
        accept_multiple_files=True,
    )

    mime_map = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
    }

    if uploaded_media:
        with st.expander("Preview Uploaded Recording(s)", expanded=True):
            for media in uploaded_media:
                ext = Path(media.name).suffix.lower()
                mime_type = mime_map.get(ext, "video/mp4")
                st.caption(f"**{media.name}**")
                if ext in (".mp4", ".mov", ".webm"):
                    st.video(media.getvalue(), format=mime_type)
                else:
                    st.audio(media.getvalue(), format=mime_type)

    if st.button("Evaluate Interview(s)", type="primary"):
        if not uploaded_media:
            st.error("Please upload at least one video or audio file.")
            return

        service = _get_service(api_key, chat_model, embed_model)
        eval_results = []
        for media in uploaded_media:
            ext = Path(media.name).suffix.lower()
            mime_type = mime_map.get(ext, "video/mp4")
            with st.spinner(f"Uploading and analyzing `{media.name}` with Gemini..."):
                try:
                    data = service.evaluate_interview_media(media.getvalue(), media.name, mime_type=mime_type)
                    eval_results.append({"filename": media.name, "data": data})
                except Exception as exc:
                    st.error(f"Failed evaluating `{media.name}`: {exc}")

        if eval_results:
            st.session_state["interview_eval_results"] = eval_results

    eval_results = st.session_state.get("interview_eval_results")
    if not eval_results:
        return

    full_report_parts = []
    for item in eval_results:
        fname = item["filename"]
        data = item["data"]
        st.divider()
        st.subheader(f"Evaluation: {fname}")

        overall_score = data.get("overall_score", 0)
        st.metric("Overall Interview Score", f"{overall_score} / 10")
        st.write(data.get("overall_feedback", ""))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Strengths**")
            for s in data.get("strengths", []):
                st.markdown(f"- {s}")
        with c2:
            st.markdown("**Areas for Improvement**")
            for a in data.get("areas_for_improvement", []):
                st.markdown(f"- {a}")

        st.markdown("### Question & Answer Breakdown")
        qa_lines = []
        for idx, qa in enumerate(data.get("qa_evaluations", []), start=1):
            cat = qa.get("category", "General")
            q = qa.get("question", "")
            ans = qa.get("answer_summary", "")
            sc = qa.get("score", 0)
            fb = qa.get("feedback", "")
            with st.expander(f"Q{idx} [{cat}] — Score: {sc}/10 | {q[:80]}"):
                st.markdown(f"**Question:** {q}")
                st.markdown(f"**Answer Summary:** {ans}")
                st.markdown(f"**Score:** {sc} / 10")
                st.markdown(f"**Feedback:** {fb}")
            qa_lines.append(f"Q{idx} [{cat}] ({sc}/10): {q}\nAnswer: {ans}\nFeedback: {fb}\n")

        with st.expander("Full Transcript"):
            st.text(data.get("transcript", ""))

        full_report_parts.append(
            f"=== {fname} (Overall Score: {overall_score}/10) ===\n"
            f"Overall Feedback: {data.get('overall_feedback', '')}\n\n"
            + "\n".join(qa_lines)
            + f"\nTranscript:\n{data.get('transcript', '')}\n"
        )

    report_text = "\n\n".join(full_report_parts)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Feedback Report (.txt)",
            data=report_text.encode("utf-8"),
            file_name="interview_feedback.txt",
            mime="text/plain",
        )
    with c2:
        st.download_button(
            "Download Raw Report (.json)",
            data=json.dumps(eval_results, indent=2).encode("utf-8"),
            file_name="interview_feedback.json",
            mime="application/json",
        )


# ---------------------------------------------------------------------------
# Module 4: AI Resume Chatbot (Cached RAG)
# ---------------------------------------------------------------------------
def render_resume_chatbot() -> None:
    st.title("AI Resume Search Chatbot")
    st.write("Upload resumes once — the FAISS vector index is cached so you can ask follow-up questions without re-embedding.")

    uploaded_files = st.file_uploader(
        "Upload Resumes",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        key="chatbot_uploader",
    )

    if not uploaded_files:
        st.info("Upload one or more resumes to start chatting.")
        return

    signature = _files_signature(uploaded_files)
    if st.session_state.get("chatbot_sig") != signature:
        service = _get_service(api_key, chat_model, embed_model)
        docs, warnings = load_uploaded_files(uploaded_files)
        for w in warnings:
            st.warning(w)
        if not docs:
            st.error("No readable text found in uploaded resumes.")
            return

        chunks = chunk_documents(docs, chunk_size=1000, overlap=150)
        with st.spinner(f"Indexing {len(chunks)} chunks from {len(docs)} resume(s) (cached for this session)..."):
            try:
                index, _ = service.build_faiss_index([c.text for c in chunks])
            except Exception as exc:
                st.error(f"Failed building resume index: {exc}")
                return

        st.session_state["chatbot_sig"] = signature
        st.session_state["chatbot_chunks"] = chunks
        st.session_state["chatbot_index"] = index
        st.session_state["chatbot_messages"] = []
        st.success(f"Indexed **{len(docs)}** resume(s) into **{len(chunks)}** searchable chunks!")

    if "chatbot_messages" not in st.session_state:
        st.session_state["chatbot_messages"] = []

    for msg in st.session_state["chatbot_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources used"):
                    for fname, score, excerpt in msg["sources"]:
                        st.markdown(f"**{fname}** (relevance `{score:.2f}`)")
                        st.caption(excerpt[:350] + ("..." if len(excerpt) > 350 else ""))

    user_question = st.chat_input("Ask about skills, experience, projects, education, or compare candidates...")
    if user_question:
        service = _get_service(api_key, chat_model, embed_model)
        st.session_state["chatbot_messages"].append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching resumes and thinking..."):
                try:
                    hits = service.search_faiss(st.session_state["chatbot_index"], user_question, top_k=6)
                    chunks = st.session_state["chatbot_chunks"]
                    retrieved = [
                        (chunks[idx].filename, score, chunks[idx].text)
                        for idx, score in hits
                    ]
                    answer = service.answer_resume_chat(
                        question=user_question,
                        retrieved_chunks=retrieved,
                        chat_history=st.session_state["chatbot_messages"][:-1],
                    )
                except Exception as exc:
                    answer = f"Error generating answer: {exc}"
                    retrieved = []

            st.markdown(answer)
            if retrieved:
                with st.expander("Sources used"):
                    for fname, score, excerpt in retrieved:
                        st.markdown(f"**{fname}** (relevance `{score:.2f}`)")
                        st.caption(excerpt[:350] + ("..." if len(excerpt) > 350 else ""))

        st.session_state["chatbot_messages"].append(
            {"role": "assistant", "content": answer, "sources": retrieved}
        )


# ---------------------------------------------------------------------------
# Module 5: Resume Score & Enhancements
# ---------------------------------------------------------------------------
def render_resume_score() -> None:
    st.title("PrecisionScore: Resume Score & Enhancements")
    st.write("Get a structured score out of 100 across Content, Format, Sections, Skills, and Style — one accurate report per resume.")

    target_role = st.text_input("Target Job Role (optional)", placeholder="e.g., Data Engineer, Java Developer")
    uploaded_files = st.file_uploader(
        "Upload Resumes to Score",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        key="score_uploader",
    )

    if st.button("Check Resume Score(s)", type="primary"):
        if not uploaded_files:
            st.error("Please upload at least one resume.")
            return

        service = _get_service(api_key, chat_model, embed_model)
        docs, warnings = load_uploaded_files(uploaded_files)
        for w in warnings:
            st.warning(w)
        if not docs:
            st.error("No readable resume text was extracted.")
            return

        results = []
        progress = st.progress(0.0, text="Scoring resumes...")
        for i, doc in enumerate(docs):
            progress.progress(i / max(len(docs), 1), text=f"Scoring {i + 1}/{len(docs)}: {doc.filename}")
            try:
                score_data = service.score_resume(doc.filename, doc.text, target_role=target_role)
                results.append({"filename": doc.filename, "data": score_data})
            except Exception as exc:
                st.error(f"Failed scoring `{doc.filename}`: {exc}")
            if i < len(docs) - 1:
                time.sleep(1.0)
        progress.progress(1.0, text="Done!")
        st.session_state["resume_score_results"] = results

    results = st.session_state.get("resume_score_results")
    if not results:
        return

    for item in results:
        fname = item["filename"]
        data = item["data"]
        cat_scores: Dict[str, int] = data.get("category_scores", {})
        total = int(data.get("total_score", sum(int(v or 0) for v in cat_scores.values())) or 0)
        name = data.get("candidate_name") or fname

        st.divider()
        st.subheader(f"{name} ({fname})")
        st.metric("Overall Resume Score", f"{total} / 100")
        st.progress(min(max(total, 0), 100) / 100.0)

        if cat_scores:
            cols = st.columns(len(cat_scores))
            for col, (k, v) in zip(cols, cat_scores.items()):
                col.metric(k, f"{v} / 20")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Positive Feedback**")
            for p in data.get("positive_feedback", []):
                st.markdown(f"- {p}")
        with c2:
            st.markdown("**Negative Feedback / Gaps**")
            for n in data.get("negative_feedback", []):
                st.markdown(f"- {n}")

        st.markdown("**Suggested Enhancements**")
        for e in data.get("suggested_enhancements", []):
            st.markdown(f"- {e}")

    st.download_button(
        "Download Score Report (.json)",
        data=json.dumps(results, indent=2).encode("utf-8"),
        file_name="resume_scores.json",
        mime="application/json",
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if selected_option == MENU_OPTIONS[0]:
    render_jd_evaluation()
elif selected_option == MENU_OPTIONS[1]:
    render_cv_ranking()
elif selected_option == MENU_OPTIONS[2]:
    render_interview_eval()
elif selected_option == MENU_OPTIONS[3]:
    render_resume_chatbot()
elif selected_option == MENU_OPTIONS[4]:
    render_resume_score()
