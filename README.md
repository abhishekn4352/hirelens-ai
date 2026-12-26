<p align="center">
  <img src="source_code/assets/3d/parkhi-3d-lockup.png" alt="Parkhi" width="660" />
</p>

<h1 align="center">Parkhi</h1>
<p align="center"><strong>Judge talent, not keywords.</strong></p>
<p align="center"><em>पारखी — someone who can judge real quality.</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-1.65+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Google_Gemini-2.5_Flash-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini" />
  <img src="https://img.shields.io/badge/FAISS-Vector_Search-00A884?style=for-the-badge" alt="FAISS" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License" />
</p>

**Parkhi** helps **HR recruiters, hiring managers, staffing agencies, and college placement cells** evaluate talent beyond keyword stuffing—from refining job descriptions and ranking bulk resumes to decoding recorded interviews—using the **Google Gemini API Free Tier** (`google-genai`) and **FAISS**.

---

## Core Modules

| Module | What It Does | Key Output |
|---|---|---|
| **1. Job Description Evaluation** | Reviews draft JDs, flags missing details, and rewrites cleanly without fabricating facts | Clarity score (`/100`), suggestions, enhanced JD saved across tabs |
| **2. CV Ranking & Screening Qs** | Multi-format ingestion (`PDF`, `DOCX`, `TXT`, `PPTX`, `HTML`, `CSV`), Gemini embeddings + FAISS cosine ranking, single-call profile extraction | Match score (`/100`), matched/missing skills, 5 HR + 10–15 technical Qs, CSV/TXT export, HTML email preview |
| **3. First-Round Interview Evaluation** | Native Gemini multimodal transcription & evaluation for `.mp4`, `.mp3`, `.wav`, `.m4a`, `.mov`, `.webm` with an **in-app media preview player** | Speaker-diarized transcript, Q&A scorecards (`/10`), overall feedback (`.txt`/`.json`) |
| **4. AI Resume Search Chatbot** | Session-cached FAISS vector index with conversational RAG | Grounded answers citing exact source filenames & relevance scores |
| **5. Resume Score & Enhancements** | Holistic ATS-style evaluation (1 combined report per resume, including multi-page PDFs) | Score (`/100`) across Content, Format, Sections, Skills, Style + actionable edits |

---

## Architecture

```mermaid
flowchart LR
    U[Recruiter / User] --> UI[Streamlit UI<br/>source_code/app.py]
    UI --> DL[Document Loader & Chunker<br/>doc_loader.py]
    UI --> GS[Gemini Service Layer<br/>gemini_service.py]
    UI --> ES[Safe SMTP Helper<br/>email_service.py]

    DL --> GS
    GS --> GM[Gemini 2.5 Flash<br/>Text + Multimodal Video/Audio]
    GS --> EM[gemini-embedding-001]
    EM --> DB[(FAISS IndexFlatIP<br/>Cosine Similarity)]
```

---

## Engineering Highlights

| Capability | Implementation |
|---|---|
| **LLM & SDK** | Official `google-genai` SDK (`gemini-2.5-flash`) with zero-cost free-tier support |
| **Interview Media** | Native Gemini File API multimodal processing for video & audio (no `ffmpeg` required) |
| **Structured Output** | Schema-guided JSON responses for consistent scoring and profile extraction |
| **Multi-page PDFs** | In-memory 1-document-per-file extraction with zero temporary file leaks |
| **Chatbot Performance** | Session-cached FAISS index keyed by uploaded file signature |
| **Email Safety** | Dark-mode-safe HTML preview with explicit recipient confirmation before sending |
| **Resilience** | Exponential backoff retry on transient `429` / `503` errors + single-call CV analysis |

---

## Project Structure

```text
parkhi/
├── .env.example              # Environment variable template
├── .gitignore                # Protects .env, .venv, generated outputs, large binaries
├── Dockerfile                # Root container build
├── README.md
└── source_code/
    ├── app.py                # Streamlit UI (5 modules + preview player)
    ├── gemini_service.py     # google-genai wrapper, retries, FAISS helpers
    ├── doc_loader.py         # In-memory multi-format loader & chunker
    ├── email_service.py      # Safe SMTP helper + HTML preview
    ├── requirements.txt      # Minimal modern dependencies (13 packages)
    ├── Dockerfile
    ├── packages.txt
    └── assets/               # Parkhi Keystone 2D/3D logos, icons & SVGs
```

---

## Quick Start

### Local (Windows PowerShell)
```powershell
# 1. Clone the repository
git clone https://github.com/abhishekn4352/parkhi.git
cd parkhi

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r source_code\requirements.txt

# 4. Configure API key (free at https://aistudio.google.com/apikey)
Copy-Item .env.example .env
# Edit .env and paste your GEMINI_API_KEY

# 5. Launch locally (localhost-only to avoid exposing app on shared Wi-Fi)
streamlit run source_code\app.py --server.address=localhost
```

### Docker
```bash
docker build -t parkhi .
docker run -p 8080:8080 -e GEMINI_API_KEY="your_key_here" parkhi
```

### Streamlit Community Cloud (Free Deploy)
1. Push this repository to GitHub.
2. Connect it on [share.streamlit.io](https://share.streamlit.io) with main file path: `source_code/app.py`.
3. Add `GEMINI_API_KEY = "your_key_here"` under **App Settings → Secrets**.

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes | — | Google AI Studio API key (also enterable in sidebar) |
| `GEMINI_CHAT_MODEL` | No | `gemini-2.5-flash` | Generation & multimodal model |
| `GEMINI_EMBED_MODEL` | No | `gemini-embedding-001` | Embedding model for FAISS |
| `SMTP_EMAIL` | No | — | Sender Gmail for shortlist emails |
| `SMTP_APP_PASSWORD` | No | — | Gmail 16-char App Password (never your login password) |

---

## Security & Privacy Notes
- **Free-Tier Data Usage:** Requests on the Gemini API Free Tier may be used by Google to improve models. Use Parkhi with synthetic/demo resumes for portfolios and campus demos—switch to a paid billing tier or local LLM before handling confidential candidate PII.
- **No Secrets Sent to Browser:** API keys and SMTP credentials are **never** pre-filled in UI input boxes. For personal local use on a trusted machine, set `USE_ENV_KEY=1` (and optionally `USE_ENV_SMTP=1`) in `.env` and run with `--server.address=localhost`.
- **Docker Safe:** `.dockerignore` excludes `**/.env` so local secrets are never copied into container images.
- **No Secrets Committed:** `.env` is gitignored; API keys and SMTP credentials are never hardcoded.

---

## License
Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
