"""Gemini API service layer (google-genai SDK) with free-tier rate-limit resilience.

Uses:
- Text/Multimodal generation (configurable via GEMINI_CHAT_MODEL)
- Embeddings (configurable via GEMINI_EMBED_MODEL) + FAISS cosine similarity
- Native video/audio transcription & evaluation via Gemini File API (no ffmpeg needed!)
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np
from google import genai
from google.genai import types

DEFAULT_CHAT_MODEL = os.environ.get("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
DEFAULT_EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")

RESUME_FIELDS = [
    "Name",
    "Job Profile",
    "Skill Set",
    "Email",
    "Phone Number",
    "Number of Years of Experience",
    "Previous Organizations and Technologies Worked With",
    "Education",
    "Certifications",
    "Projects",
    "Location",
]


def _extract_json(text: str) -> Dict[str, Any]:
    """Parse JSON safely from model output, handling optional markdown fences."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return {}


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "503",
            "500",
            "resource_exhausted",
            "unavailable",
            "overloaded",
            "high demand",
            "quota",
            "rate limit",
            "too many requests",
            "temporarily",
        )
    )


def _with_retry(fn: Callable[[], Any], max_retries: int = 3, base_delay: float = 2.5) -> Any:
    """Retry Gemini calls with exponential backoff on free-tier 429/503 transient errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_exc  # pragma: no cover


class GeminiHRService:
    """Unified wrapper around Gemini API for all HireLens AI modules."""

    def __init__(
        self,
        api_key: str,
        chat_model: str = DEFAULT_CHAT_MODEL,
        embed_model: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("GEMINI_API_KEY is missing. Add it to .env or the sidebar.")
        self.api_key = api_key.strip()
        self.chat_model = chat_model.strip() or DEFAULT_CHAT_MODEL
        self.embed_model = embed_model.strip() or DEFAULT_EMBED_MODEL
        self.client = genai.Client(api_key=self.api_key)

    def _generate_json(self, prompt: str, temperature: float = 0.2) -> Dict[str, Any]:
        def _call():
            return self.client.models.generate_content(
                model=self.chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                ),
            )

        response = _with_retry(_call)
        data = _extract_json(response.text or "")
        if not data:
            raise ValueError(f"Model returned non-JSON response:\n{(response.text or '')[:500]}")
        return data

    def _generate_text(self, prompt: str, temperature: float = 0.3) -> str:
        def _call():
            return self.client.models.generate_content(
                model=self.chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )

        response = _with_retry(_call)
        return (response.text or "").strip()

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed texts in batches and return L2-normalized float32 matrix for cosine search."""
        if not texts:
            return np.zeros((0, 0), dtype="float32")

        all_vectors: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:6000] if t.strip() else " " for t in texts[i : i + batch_size]]

            def _call(b=batch):
                return self.client.models.embed_content(
                    model=self.embed_model,
                    contents=b,
                )

            response = _with_retry(_call)
            embeddings = getattr(response, "embeddings", None) or []
            for emb in embeddings:
                all_vectors.append(list(emb.values))

        matrix = np.array(all_vectors, dtype="float32")
        faiss.normalize_L2(matrix)
        return matrix

    def build_faiss_index(self, texts: List[str]) -> Tuple[faiss.IndexFlatIP, np.ndarray]:
        """Build normalized inner-product FAISS index (cosine similarity)."""
        matrix = self.embed_texts(texts)
        if matrix.size == 0:
            raise ValueError("No text available to index.")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return index, matrix

    def search_faiss(
        self,
        index: faiss.IndexFlatIP,
        query: str,
        top_k: int,
    ) -> List[Tuple[int, float]]:
        """Return list of (doc_index, cosine_similarity_score) sorted descending."""
        query_vec = self.embed_texts([query])
        k = min(max(top_k, 1), index.ntotal)
        scores, indices = index.search(query_vec, k)
        results: List[Tuple[int, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                results.append((int(idx), float(score)))
        return results

    def list_available_models(self) -> List[str]:
        """Quick health check returning available model names."""
        names = []
        for m in self.client.models.list():
            name = getattr(m, "name", "")
            if name:
                names.append(name)
        return names

    # ---------------- Module 1: Job Description Evaluation ----------------
    def evaluate_job_description(self, job_title: str, job_description: str) -> Dict[str, Any]:
        prompt = f"""You are a senior HR talent acquisition specialist.
Analyze the provided Job Title and Job Description.

Job Title: {job_title}
Job Description:
{job_description}

Return a JSON object with this exact schema:
{{
  "suggestions": ["short actionable suggestion 1", "suggestion 2", ...],
  "missing_elements": ["e.g. compensation range", "years of experience", ...],
  "enhanced_job_description": "A clear, compelling, well-structured rewrite using ONLY facts present in the original input without inventing company names, salary figures, or fake requirements. Use placeholders like [Company Name] only if needed.",
  "clarity_score": 0
}}
Keep clarity_score as an integer from 0 to 100 rating the original JD."""
        return self._generate_json(prompt, temperature=0.25)

    # ---------------- Module 2: CV Ranking & Screening Questions ----------------
    def analyze_resume_for_jd(
        self,
        filename: str,
        resume_text: str,
        job_description: str,
    ) -> Dict[str, Any]:
        """Single combined call (saves free-tier API quota): extract profile, score fit, and generate Qs."""
        prompt = f"""You are an expert technical recruiter and HR evaluator.
Evaluate the candidate resume strictly against the provided Job Description.

Filename: {filename}
Job Description:
{job_description[:6000]}

Resume Content:
{resume_text[:12000]}

Return a JSON object with this exact schema:
{{
  "profile": {{
    "Name": "",
    "Job Profile": "",
    "Skill Set": "",
    "Email": "",
    "Phone Number": "",
    "Number of Years of Experience": "",
    "Previous Organizations and Technologies Worked With": "",
    "Education": "",
    "Certifications": "",
    "Projects": "",
    "Location": ""
  }},
  "match_score": 0,
  "match_summary": "2-3 sentence rationale explaining the score.",
  "matched_skills": ["skill1", "skill2"],
  "missing_skills": ["skill1", "skill2"],
  "hr_questions": ["5 tailored HR interview questions"],
  "technical_questions": ["10 to 15 tailored technical interview questions tied to the candidate's projects, skills, and the JD"]
}}
Rules:
- Use "" for any profile field not found in the resume (do not fabricate email/phone/details).
- match_score must be an integer 0-100 reflecting realistic fit to the JD.
- Provide exactly 5 hr_questions and 10 to 15 technical_questions."""
        data = self._generate_json(prompt, temperature=0.25)
        profile = data.get("profile") or {}
        normalized_profile = {k: str(profile.get(k, "") or "").strip() for k in RESUME_FIELDS}
        data["profile"] = normalized_profile
        return data

    # ---------------- Module 3: First-Round Interview Video/Audio Eval ----------------
    def evaluate_interview_media(
        self,
        file_bytes: bytes,
        filename: str,
        mime_type: str = "video/mp4",
    ) -> Dict[str, Any]:
        """Transcribe and evaluate interview video/audio natively using Gemini File API."""
        suffix = os.path.splitext(filename)[1] or ".mp4"
        tmp_path = None
        uploaded_remote = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            uploaded_remote = _with_retry(
                lambda: self.client.files.upload(
                    file=tmp_path,
                    config=types.UploadFileConfig(mime_type=mime_type, display_name=filename),
                )
            )

            # Wait for video/audio processing to become ACTIVE
            max_wait_sec = 180
            elapsed = 0
            while getattr(uploaded_remote, "state", None) is not None:
                state_name = getattr(uploaded_remote.state, "name", str(uploaded_remote.state))
                if state_name == "ACTIVE":
                    break
                if state_name == "FAILED":
                    raise RuntimeError("Gemini failed to process the uploaded media file.")
                if elapsed >= max_wait_sec:
                    raise TimeoutError("Timed out waiting for Gemini to process the media file.")
                time.sleep(3)
                elapsed += 3
                uploaded_remote = self.client.files.get(name=uploaded_remote.name)

            prompt = """Analyze this interview recording carefully.
1. Produce an accurate transcript with speaker labels (Interviewer / Candidate) if distinguishable.
2. Extract each interview question and the candidate's answer.
3. Score each answer out of 10 based on relevance, accuracy, depth, and communication clarity.
4. Provide an overall performance evaluation.

Return ONLY valid JSON with this exact schema:
{
  "transcript": "Full transcript text",
  "qa_evaluations": [
    {
      "category": "HR or Technical",
      "question": "",
      "answer_summary": "",
      "score": 0,
      "feedback": ""
    }
  ],
  "overall_score": 0,
  "strengths": ["..."],
  "areas_for_improvement": ["..."],
  "overall_feedback": "Concise final summary"
}
Scores must be integers 0-10."""

            def _call():
                return self.client.models.generate_content(
                    model=self.chat_model,
                    contents=[uploaded_remote, prompt],
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        response_mime_type="application/json",
                    ),
                )

            response = _with_retry(_call)
            data = _extract_json(response.text or "")
            if not data:
                raise ValueError(f"Could not parse evaluation JSON:\n{(response.text or '')[:500]}")
            return data
        finally:
            if uploaded_remote is not None:
                try:
                    self.client.files.delete(name=uploaded_remote.name)
                except Exception:
                    pass
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    # ---------------- Module 4: Resume Chatbot (RAG) ----------------
    def answer_resume_chat(
        self,
        question: str,
        retrieved_chunks: List[Tuple[str, float, str]],
        chat_history: List[Dict[str, str]],
    ) -> str:
        """Answer recruiter questions grounded strictly in retrieved resume chunks."""
        context_blocks = []
        for idx, (fname, score, text) in enumerate(retrieved_chunks, start=1):
            context_blocks.append(f"[Source {idx}: {fname} | relevance {score:.2f}]\n{text}")
        context = "\n\n---\n\n".join(context_blocks) or "No matching resume context found."

        recent_history = chat_history[-6:]
        history_text = "\n".join(
            f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent_history
        )

        prompt = f"""You are a helpful GenAI Resume Search Assistant for HR recruiters.
Answer the recruiter's question using ONLY the provided resume excerpts.
Always mention the source filename(s) when referencing a candidate.
If the information is not present in the excerpts, state that clearly instead of guessing.

Recent Conversation:
{history_text or "(none)"}

Retrieved Resume Excerpts:
{context}

Recruiter Question:
{question}

Answer clearly and concisely (use bullet points if listing multiple candidates):"""
        return self._generate_text(prompt, temperature=0.2)

    # ---------------- Module 5: Resume Score & Enhancements ----------------
    def score_resume(
        self,
        filename: str,
        resume_text: str,
        target_role: str = "",
    ) -> Dict[str, Any]:
        role_context = target_role.strip() or "General / infer from resume"
        prompt = f"""You are a senior career coach and ATS resume evaluator.
Evaluate the following resume out of 100 across 5 criteria (20 points each):
1. Content (relevance, measurable achievements, completeness)
2. Format (organization, clarity, structure)
3. Sections (education, experience, skills, certifications, projects)
4. Skills (alignment with target role: {role_context})
5. Style (concise, professional, action-oriented wording)

Filename: {filename}
Resume Content:
{resume_text[:12000]}

Return a JSON object with this exact schema:
{{
  "candidate_name": "",
  "total_score": 0,
  "category_scores": {{
    "Content": 0,
    "Format": 0,
    "Sections": 0,
    "Skills": 0,
    "Style": 0
  }},
  "positive_feedback": ["strength 1", "strength 2"],
  "negative_feedback": ["gap/issue 1", "gap/issue 2"],
  "suggested_enhancements": ["specific rewrite or addition 1", "action 2"]
}}
Each category score must be an integer 0-20 and total_score must equal their sum (0-100)."""
        return self._generate_json(prompt, temperature=0.2)
