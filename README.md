# CareerAgentPro

<div align="center">

![CareerAgentPro](https://img.shields.io/badge/CareerAgentPro-v2.0.0-blue?style=for-the-badge)
[![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)](LICENSE)
[![Next.js](https://img.shields.io/badge/Next.js-16.4-black?style=for-the-badge&logo=next.js)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.116-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![TypeScript](https://img.shields.io/badge/TypeScript-100%25-blue?style=for-the-badge&logo=typescript)](https://www.typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green?style=for-the-badge)](https://langchain.com/)

Compare job descriptions, tailor a résumé and prepare for interviews.

_Automate job search, optimize resumes with AI, and land your dream role_

[🌐 Live Demo](https://mangeshraut712.github.io/career-agent-pro/) · [📖 Documentation](#-features) · [🚀 Quick Start](#-quick-start) · [💡 Examples](#-examples)

</div>

Use the sample résumé for a first comparison. Check suggested edits against your actual work before exporting an application.

[Sample résumé](sample_resume.txt) · [Web client](frontend) · [Service code](backend)

## Screenshots

Framed captures of the live app (current UI).

<div align="center">

<img src="docs/screenshots/01-home.webp" alt="CareerAgentPro home: land the job with AI" width="720" />

<img src="docs/screenshots/02-jobs.webp" alt="CareerAgentPro jobs: paste a posting and see the fit" width="720" />

<img src="docs/screenshots/03-dashboard.webp" alt="CareerAgentPro dashboard: job search in one place" width="720" />

<img src="docs/screenshots/04-resumes.webp" alt="CareerAgentPro resumes: forge a resume for each job" width="720" />

</div>

---

## 📋 Table of Contents

- [Screenshots](#screenshots)
- [✨ Features](#-features)
- [🎯 Why CareerAgentPro?](#-why-careeragentpro)
- [🛠️ Tech Stack](#️-tech-stack)
- [🚀 Quick Start](#-quick-start)
- [📚 Usage Guide](#-usage-guide)
- [🌐 API Documentation](#-api-documentation)
- [🎨 Design System](#-design-system)
- [📦 Project Structure](#-project-structure)
- [🧪 Testing](#-testing)
- [🚢 Deployment](#-deployment)
- [🤝 Contributing](#-contributing)
- [📝 License](#-license)

---

## ✨ Features

<table>
  <tr>
    <td width="50%">
      <h3>🎯 Core AI Features</h3>
      <ul>
        <li><strong>Smart Resume Parsing</strong> - AI extracts and structures resume data from PDFs</li>
        <li><strong>Job URL Extraction</strong> - Automatically scrapes job details from any posting</li>
        <li><strong>AI Resume Enhancement</strong> - Get personalized, job-specific improvements</li>
        <li><strong>Cover Letter Generation</strong> - AI creates compelling, customized cover letters</li>
        <li><strong>ATS Optimization</strong> - Score and optimize for applicant tracking systems</li>
        <li><strong>Job Fit Analysis</strong> - Deep competency matching between skills and requirements</li>
        <li><strong>Multi-Format Export</strong> - Export to PDF, DOCX, and LaTeX formats</li>
      </ul>
    </td>
    <td width="50%">
      <h3>🎯 Advanced Quality Framework</h3>
      <ul>
        <li><strong>6-Point Bullet Builder</strong> - Structured bullet points with AI validation</li>
        <li><strong>Competency Assessment</strong> - Analyze skills across 10 professional categories</li>
        <li><strong>Language Spinning</strong> - Adapt content for different company stages</li>
        <li><strong>Resume Verification</strong> - Comprehensive quality scoring with feedback</li>
        <li><strong>Master Bullet Library</strong> - Organize and reuse your best bullet points</li>
        <li><strong>Multi-Track Outreach</strong> - Generate email sequences and LinkedIn messages</li>
        <li><strong>Interview Coach</strong> - Practice with AI-generated interview questions</li>
      </ul>
    </td>
  </tr>
</table>

---

## 🎯 Why CareerAgentPro?

<div align="center">

| Problem                                           | CareerAgentPro Solution                                        |
| ------------------------------------------------- | -------------------------------------------------------------- |
| ⏰ **Hours spent customizing resumes**            | ⚡ AI generates tailored versions in seconds                   |
| 📝 **Generic cover letters that don't stand out** | ✨ Personalized letters based on job & your experience         |
| 🤷 **No idea if you're a good fit for a role**    | 📊 Deep analysis with competency matching & gap identification |
| 😰 **Applying to 100s of jobs manually**          | 🤖 Automated workflows for applications & outreach             |
| 📉 **ATS rejection without knowing why**          | 🎯 Real-time ATS optimization & scoring                        |
| 🔍 **Lost track of applications**                 | 📋 Centralized dashboard for all job tracking                  |

</div>

---

## 🛠️ Tech Stack

### Frontend

<p align="left">
  <img src="https://img.shields.io/badge/Next.js-16.4-black?style=flat-square&logo=next.js" alt="Next.js"/>
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react" alt="React"/>
  <img src="https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square&logo=typescript" alt="TypeScript"/>
  <img src="https://img.shields.io/badge/Tailwind_CSS-4-38B2AC?style=flat-square&logo=tailwind-css" alt="Tailwind"/>
  <img src="https://img.shields.io/badge/Framer_Motion-11-FF0055?style=flat-square&logo=framer" alt="Framer Motion"/>
</p>

### Backend

<p align="left">
  <img src="https://img.shields.io/badge/FastAPI-0.116-009688?style=flat-square&logo=fastapi" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/OpenRouter_AI-API-8A2BE2?style=flat-square" alt="OpenRouter"/>
  <img src="https://img.shields.io/badge/LangChain-0.3-1976D2?style=flat-square" alt="LangChain"/>
  <img src="https://img.shields.io/badge/Pydantic-2.11-E92063?style=flat-square" alt="Pydantic"/>
  <img src="https://img.shields.io/badge/sse--starlette-2.2-green?style=flat-square" alt="SSE Starlette"/>
  <img src="https://img.shields.io/badge/pytest-8.3-blue?style=flat-square" alt="pytest"/>
</p>

### Real-Time & Streaming

<p align="left">
  <img src="https://img.shields.io/badge/SSE-Streaming_Responses-green?style=flat-square" alt="SSE"/>
  <img src="https://img.shields.io/badge/LangChain-Chains_+_Structured_Output-blue?style=flat-square" alt="LangChain Chains"/>
  <img src="https://img.shields.io/badge/Event_Source-Real--Time_UI-orange?style=flat-square" alt="EventSource"/>
</p>

### Deployment & Tools

<p align="left">
  <img src="https://img.shields.io/badge/GitHub_Pages-Production-222?style=flat-square&logo=github" alt="GitHub Pages"/>
  <img src="https://img.shields.io/badge/Git-Version_Control-F05032?style=flat-square&logo=git" alt="Git"/>
  <img src="https://img.shields.io/badge/npm-Package_Manager-CB3837?style=flat-square&logo=npm" alt="npm"/>
</p>

---

## 🚀 Quick Start

### Prerequisites

Before you begin, ensure you have:

- ✅ **Python 3.12+** ([Download](https://www.python.org/downloads/))
- ✅ **Node.js 22.12+ (22.x recommended)** ([Download](https://nodejs.org/))
- ✅ **OpenRouter API Key** ([Get Free Key](https://openrouter.ai/keys))

### Installation

#### 1️⃣ Clone the Repository

```bash
git clone https://github.com/mangeshraut712/career-agent-pro.git
cd career-agent-pro
```

#### 2️⃣ Setup Backend

```bash
cd backend

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add: OPENROUTER_API_KEY=sk-or-v1-your-key-here

# Start backend server
uvicorn main:app --reload --port 8000
```

**Expected Output:**

```
🚀 AI MODE ENABLED
✅ OpenRouter API Key: Configured
✅ AI Features: ACTIVE
✅ Model: qwen/qwen-2.5-coder-32b-instruct

INFO: Uvicorn running on http://127.0.0.1:8000
```

#### 3️⃣ Setup Frontend

```bash
# In a new terminal
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

**Expected Output:**

```
▲ Next.js 16.1.1
- Local:        http://localhost:3000
✓ Ready in 921ms
```

#### 4️⃣ Access Application

Open your browser and navigate to:

- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000/health

---

## 📚 Usage Guide

### 1. Resume Enhancement Workflow

```mermaid
graph LR
    A[Upload Resume] --> B[AI Parses Data]
    B --> C[Paste Job URL]
    C --> D[AI Analyzes Fit]
    D --> E[Get Tailored Suggestions]
    E --> F[Apply Changes]
    F --> G[Export Enhanced Resume]
```

**Steps:**

1. Go to **Profile** → Upload your resume (PDF/DOCX/TXT)
   - For TXT, prefer UTF-8. The importer also recognizes UTF-16 and UTF-32 with a byte-order mark. If a file without a marker isn’t valid UTF-8, it tries Windows-1252 for punctuation such as smart quotes, then Latin-1 if Windows-1252 decoding fails.
2. Watch real-time AI parsing via Server-Sent Events
3. Navigate to **Jobs** → Paste job posting URL
4. Go to **Resumes** and click **Draft résumé**.
   - **Apply AI Edit** saves the suggested summary only. Select job skills you have and click **Add selected skills** to save them separately.
5. Review and apply personalized improvements
   - Check the graduation year for each education entry. PDF and DOCX downloads include saved years and omit blank ones. Older profiles can also supply the year through `graduation_year` or `year` without being saved again.
6. Export to PDF/DOCX/LaTeX

If DejaVu Sans is unavailable, PDF export uses Helvetica. It preserves common punctuation and currency symbols such as •, ’, — and €. Check the downloaded PDF for unsupported characters, which appear as question marks in this fallback.

### 2. Cover Letter Generation

**Steps:**

1. Ensure profile and job are loaded
2. Go to **Communication** page
3. Select "Cover Letter" type
4. Click "Generate with AI"
5. Review AI-generated letter
6. Choose **Copy Source** to copy the draft. Switching message types clears the draft and cancels any pending request in the editor. If the browser blocks clipboard access, select the text and copy it manually or retry.

### 3. Outreach Strategy

**Steps:**

1. Load target job posting
2. Go to **Outreach** page
3. Click "Generate Strategy"
4. Get multi-track plan:
   - Email sequences (3-5 touches)
   - LinkedIn connection requests
   - Follow-up templates
   - Hiring manager messages
5. Select a draft and choose **Copy Source**. The copy includes the subject when present. If copying fails, the message remains available to select manually.

---

## 🌐 API Documentation

### Health Check

```bash
GET /health

Response:
{
  "status": "healthy",
  "service": "CareerAgentPro",
  "version": "1.0.0",
  "environment": "development",
  "checks": {
    "api": "ok",
    "ai_service": "AI"
  },
  "ai_configuration": {
    "enabled": true,
    "model": "qwen/qwen-2.5-coder-32b-instruct",
    "mode": "AI"
  },
  "features": {
    "resume_parsing": true,
    "resume_enhancement": true,
    "job_extraction": true,
    "cover_letter_generation": true,
    "export_pdf": true,
    "export_docx": true,
    "export_latex": true,
    "ai_fallbacks": true
  }
}
```

### Resume Parsing

The profile editor applies a résumé upload only after parsing finishes.
If the connection stops early or you edit the profile while the upload is
running, the editor keeps your draft. Upload the file again to retry.
A missing employment end date stays blank. Use an explicit range such as
`Jan 2024 - Present` or `Jan 2024 to Present` to identify a current role.
Compact ranges such as `2020-Present` and `Jan 2021-Dec 2022` also work.
The editor also recognizes `2020-01-2022-10`, `05/21-12/22` and `Jan '21-Dec '22` as ranges.
A single ISO date such as `2023-11-24` stays intact.
Explicit start and end fields take precedence over a less precise range.

Both `/parse-resume` and `/parse-resume-stream` can recover contact details and
labelled sections locally when the AI provider is unavailable or returns an
unusable profile. When a partial response omits contact details or gives them
the wrong type, both routes keep the details extracted from the upload.
For LinkedIn and GitHub, use direct profile links or labelled handles such as
`LinkedIn: ada-l | GitHub: @ada`. Repository links are skipped.
A name can share a header line with links or labelled details such as
`Phone Number:` and `Email Address:`. Both routes return the
professional headline as `jobTitle` even if the provider calls it `title`.
Missing or malformed skills, projects, experience, education
and certifications can be recovered individually. Explicit empty lists are
preserved in an otherwise usable profile.

Use explicit headings such as `Technical Skills:` and `Selected Projects`.
Separate skills with commas, vertical bars or bullets. Include a parenthesized
technology or a month and year range in each project heading. Keep its bullets
together. A standalone title such as `Managed Services Portal` between bullet
lists can also start a new project. Use separate headings for `Experience`,
`Education` and `Certifications`, with one certification per line.

```bash
POST /parse-resume
Content-Type: multipart/form-data

Body: { "file": resume.pdf }

Response:
{
  "name": "John Doe",
  "email": "john@example.com",
  "skills": ["Python", "JavaScript", ...],
  "experience": [...],
  "education": [...]
}
```

### Job Extraction

```bash
POST /extract-job
Content-Type: application/json

Body: {
  "url": "https://www.linkedin.com/jobs/view/123456"
}

Response:
{
  "title": "Senior Software Engineer",
  "company": "Tech Corp",
  "requirements": [...],
  "qualifications": [...]
}
```

### Resume Enhancement

```bash
POST /enhance-resume
Content-Type: application/json

Body: {
  "resume_data": {
    "name": "Ada Lovelace",
    "email": "ada@example.com",
    "summary": "Built analytical engines.",
    "experience": [],
    "education": [],
    "skills": ["Python"]
  },
  "job_description": {
    "title": "Senior Software Engineer",
    "company": "Tech Corp",
    "description": "Build Python services.",
    "skills": ["Python"]
  }
}

Response:
{
  "ats_score": 85,
  "score_breakdown": {
    "skills_match": 85,
    "experience_relevance": 80,
    "keyword_density": 90,
    "education": 85,
    "format_quality": 85
  },
  "score": 85,
  "feedback": "Strong skill overlap with the role.",
  "tailored_summary": "Engineer focused on Python services.",
  "suggestions": ["Add metrics to the current role"],
  "section_improvements": {
    "summary": {
      "current": "Built analytical engines.",
      "issues": [],
      "suggested": "Engineer focused on Python services.",
      "tips": []
    }
  },
  "enhanced_resume": {
    "name": "Ada Lovelace",
    "email": "ada@example.com",
    "summary": "Engineer focused on Python services.",
    "experience": [],
    "education": [],
    "skills": ["Python"]
  }
}
```

`score` is a legacy alias of `ats_score`, and `score_breakdown` holds the five sub-scores it is computed from. `section_improvements` has one entry per resume section, and each entry has its own shape: `summary` uses `current`/`issues`/`suggested`/`tips`, `skills` uses `matched`/`missing`/`suggested_additions`, `experience` uses `items`/`general_tips`. `enhanced_resume` is the rewritten resume in the same shape as the `resume_data` you sent.

**[Full API Documentation →](#-api-documentation)**

### ⚡ Real-Time Streaming (SSE) — NEW

All streaming endpoints return `text/event-stream`. Connect from frontend with `EventSource`.

```bash
# Stream job analysis in real-time
GET /api/stream/analyze?job_description=...&resume_data=...

# Stream cover letter being written
GET /api/stream/cover-letter?job_description=...&resume_data=...

# Stream resume tailoring walkthrough
GET /api/stream/tailor-resume?job_description=...&resume_data=...

# Stream career coaching chat
GET /api/stream/chat?message=How+do+I+negotiate+a+remote+offer?
```

**Frontend usage:**

```javascript
const source = new EventSource(
  "/api/stream/analyze?job_description=...&resume_data=...",
);
source.onmessage = (e) => {
  const { content } = JSON.parse(e.data);
  appendToUI(content); // word-by-word rendering
};
source.addEventListener("done", () => source.close());
```

### 🔗 LangChain Chains — NEW

Structured output with reliable JSON parsing via LangChain chains.

```bash
# Job fit analysis (structured output)
POST /langchain/analyze-fit
Body: { "job_description": "...", "resume_data": {...} }

# Resume tailoring suggestions
POST /langchain/tailor-resume
Body: { "job_description": "...", "resume_data": {...} }

# Cover letter generation
POST /langchain/cover-letter
Body: { "job_description": "...", "resume_data": {...}, "template_type": "professional" }

# Full sequential pipeline (fit → tailor → cover letter)
POST /langchain/full-pipeline
Body: { "job_description": "...", "resume_data": {...}, "template_type": "professional" }
```

The `/langchain/full-pipeline` endpoint demonstrates **chain composition**:

1. `JobFitAnalysis` chain → structured fit score + gaps
2. `ResumeTailoring` chain → tailored summary + keyword suggestions
3. `CoverLetterDraft` chain → personalized cover letter

Each chain uses `JsonOutputParser` with Pydantic schemas for reliable structured output.

### Assessment, tracking, and autofill behavior

- **Fit score** is the weighted average of the competency areas the job description actually mentions. A role that only asks for Python can still score 100 when that skill is present. Keywords match whole terms, so Java does not count as JavaScript.
- **Job fit advice** uses those same scored areas for strengths, gaps and suggested experience to highlight. An empty profile gets no strengths even when the job lists only one skill.
- **Partial résumés** can omit skills and experience. Job fit uses a role’s bullet points when the description is empty and ignores non-text entries.
- **Application decision**: proceed when fit is at least 85 and interest is at least 8; present the role when fit is at least 75 and interest is at least 6; otherwise archive it. A high-interest keyword cannot rescue a weak fit.
- **Saved jobs** keep their full analysis on the dashboard. Changing an application status or removing a job does not drop the description, skills, or match score, and a saved status is still there after reload. If another tab changes the tracker, reload before saving, removing a job or changing its status.
- **Job URL fetch** follows up to three redirects, and every hop must stay on an allowlisted host that resolves to a public address.
- **Autofill** leaves work authorization, location, and demographic answers blank unless you supplied them. The API does not default those fields to a city, "Yes", or a demographic category.
- **Free-text inputs** such as job descriptions are capped (20,000 characters). Bullet batches are capped at 100 items, and request bodies over 12MB are rejected.
- **Tokens** are signed with PyJWT. `python-jose` is not installed; it is unmaintained and has known token-parsing vulnerabilities. Frontend dependencies are updated to the patched Next.js 16.4.3, Zod 4.6.7, and Vitest 5.0.5 releases.

---

## 🎨 Design System

CareerAgentPro follows **Apple's Human Interface Guidelines** for a premium, consistent experience.

### Design Principles

- ✨ **Glassmorphism** - Frosted glass effect with blur
- 🎭 **Dark Mode** - Automatic theme switching
- 📱 **Responsive** - Mobile-first design
- ⚡ **Smooth Animations** - Framer Motion powered
- 🎯 **Consistent Spacing** - 8pt grid system

### Color Palette

| Mode      | Background | Primary   | Success   | Warning   | Error     |
| --------- | ---------- | --------- | --------- | --------- | --------- |
| **Light** | `#ffffff`  | `#0071e3` | `#34c759` | `#ff9500` | `#ff3b30` |
| **Dark**  | `#000000`  | `#0a84ff` | `#30d158` | `#ff9f0a` | `#ff453a` |

### Typography

- **Font Family**: SF Pro Display, Inter, System UI
- **Headings**: 48px - 60px (Bold, Black)
- **Body**: 16px - 18px (Regular, Medium)
- **Small**: 12px - 14px (Regular)

---

## 📦 Project Structure

```
career-agent-pro/
├── 📁 backend/                  # Python FastAPI backend
│   ├── 📁 api/                  # Serverless entry point
│   │   └── index.py             # Vercel serverless handler
│   ├── 📁 routers/              # Modular API routes
│   │   ├── resume.py            # Resume endpoints
│   │   ├── job.py               # Job endpoints
│   │   ├── communication.py     # Communication endpoints
│   │   ├── export.py            # Export endpoints
│   │   └── autofill.py          # Autofill endpoints
│   ├── 📁 services/             # Business logic & AI
│   │   ├── ai_service.py        # OpenRouter integration
│   │   ├── job_service.py       # Job scraping
│   │   ├── export_service.py    # PDF/DOCX/LaTeX
│   │   ├── bullet_validator.py  # 6-point validation
│   │   ├── competency_assessor.py
│   │   ├── outreach_service.py
│   │   └── ... (15+ services)
│   ├── 📁 tests/                # Unit tests
│   ├── main.py                  # FastAPI app
│   ├── schemas.py               # Pydantic models
│   ├── env_loader.py            # Environment config
│   └── requirements.txt         # Python dependencies
│
├── 📁 frontend/                 # Next.js 16 frontend
│   ├── 📁 src/
│   │   ├── 📁 app/              # App router pages
│   │   │   ├── page.tsx         # Landing
│   │   │   ├── dashboard/       # Dashboard
│   │   │   ├── jobs/            # Job analyzer
│   │   │   ├── profile/         # Profile manager
│   │   │   ├── resumes/         # Resume enhancer
│   │   │   ├── communication/   # Cover letters
│   │   │   ├── outreach/        # Outreach strategy
│   │   │   ├── interview/       # Interview coach
│   │   │   ├── bullet-library/  # Bullet manager
│   │   │   └── fit-analysis/    # Fit analyzer
│   │   ├── 📁 components/       # React components
│   │   │   ├── ui/              # AppleCard, AppleButton, Toast
│   │   │   ├── dashboard/       # Dashboard widgets
│   │   │   ├── jobs/            # Job components
│   │   │   ├── resume/          # Resume tools
│   │   │   └── layout/          # Navbar, PageLayout
│   │   ├── 📁 lib/              # Utilities
│   │   │   ├── api.ts          # API configuration
│   │   │   ├── animations.ts   # Shared animations
│   │   │   ├── utils.ts        # Helper functions
│   │   │   ├── errors.ts       # Error handling
│   │   │   ├── constants.ts    # Constants
│   │   │   ├── design-tokens.ts # Design system
│   │   │   ├── secureStorage.ts # Encrypted storage
│   │   │   └── storageKeys.ts  # Storage keys
│   │   ├── 📁 types/            # TypeScript types
│   │   │   └── shared.ts       # Shared interfaces
│   │   └── 📁 hooks/            # Custom hooks
│   │       └── useAppData.ts   # Data hook
│   ├── package.json             # Frontend deps
│   └── postcss.config.mjs       # Tailwind v4 via PostCSS
│
├── .env.example                 # Environment template
├── .gitignore                   # Git ignore rules
├── vercel.json                  # Vercel config
├── LICENSE                      # MIT License
└── README.md                    # This file
```

---

## 🧪 Testing

### Backend Tests

```bash
cd backend

# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Test specific module
pytest tests/test_main.py
```

### Frontend Tests

```bash
cd frontend

# Lint check
npm run lint

# Type check
npm run type-check

# Unit tests
npm test

# Build test
npm run build
```

### Manual Testing

```bash
# 1. Start servers
cd backend && uvicorn main:app --reload &
cd frontend && npm run dev &

# 2. Open browser
open http://localhost:3000

# 3. Test workflow
#    - Upload resume at /profile
#    - Extract job at /jobs
#    - Get suggestions at /resumes
#    - Generate cover letter at /communication
#    - Export to PDF
```

---

## 🚢 Deployment

### Preview the GitHub Pages build locally

The export is static, so use a static file server rather than `next start`.
On macOS or Linux with Python 3 and the frontend dependencies installed, run
from the repository root:

```bash
cd frontend
npm run build
preview_root="$(mktemp -d)"
ln -s "$PWD/out" "$preview_root/career-agent-pro"
python3 -m http.server --bind 127.0.0.1 --directory "$preview_root" 8000
```

Open <http://127.0.0.1:8000/career-agent-pro/>. The preview serves the frontend
only; it does not start FastAPI. After stopping the server with Ctrl+C, clean up
with `rm "$preview_root/career-agent-pro" && rmdir "$preview_root"`.

### Deploy to GitHub Pages (Recommended)

The frontend is a static Next.js export. GitHub Actions builds `frontend/out` and deploys with `actions/deploy-pages`.

1. Pages is configured with `build_type=workflow`.
2. Push (or merge) to `main`.
3. The **Deploy GitHub Pages** workflow uploads the artifact and publishes:

   `https://mangeshraut712.github.io/career-agent-pro/`

The site uses `basePath` `/career-agent-pro`. The FastAPI backend is not hosted on GitHub Pages; run it locally (`uvicorn`) and set `NEXT_PUBLIC_API_URL` if you need live API calls.

#### Verify Deployment

```bash
curl -sI https://mangeshraut712.github.io/career-agent-pro/
# HTTP/2 200
```

### Environment Variables

| Variable              | Description        | Required | Example        |
| --------------------- | ------------------ | -------- | -------------- |
| `OPENROUTER_API_KEY`  | OpenRouter API key | ✅ Yes   | `sk-or-v1-xxx` |
| `ENVIRONMENT`         | Environment mode   | No       | `production`   |
| `PYTHON_VERSION`      | Python version     | No       | `3.12`         |
| `NEXT_PUBLIC_API_URL` | API endpoint       | No       | `/api`         |

---

## 💡 Examples

### Example: AI Resume Enhancement

```typescript
// Local API. The running app prefixes this with NEXT_PUBLIC_API_URL.
const response = await fetch("http://localhost:8000/enhance-resume", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    resume_data: profileData,
    job_description: jobData,
  }),
});

const { suggestions, ats_score } = await response.json();
// suggestions: string[]
// ats_score: 0-100 ATS compatibility score
```

### Example: Cover Letter Generation

```typescript
const response = await fetch("http://localhost:8000/generate-cover-letter", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    resume_data: profileData,
    job_description: {
      title: "Senior Developer",
      company: "Tech Corp",
      description: "Build Python services.",
    },
  }),
});

const { content } = await response.json();
// content: the letter text
```

---

## 🐛 Troubleshooting

<details>
<summary><b>Backend won't start</b></summary>

```bash
# Check Python version
python3 --version  # Should be 3.12+

# Verify API key
cat backend/.env | grep OPENROUTER

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

</details>

<details>
<summary><b>"AI not configured" error</b></summary>

```bash
# Verify API key is loaded
cd backend
python3 -c "from env_loader import get_ai_status; import json; print(json.dumps(get_ai_status(), indent=2))"

# Check API key format
# Should start with: sk-or-v1-
# Should be 73 characters long
```

</details>

<details>
<summary><b>Frontend can't connect to backend</b></summary>

```bash
# Verify backend is running
curl http://localhost:8000/health

# Check frontend API configuration
cat frontend/src/lib/api.ts

# Check CORS settings
# backend/main.py should allow localhost:3000
```

</details>

<details>
<summary><b>GitHub Pages deployment fails</b></summary>

1. Confirm Pages is enabled with `build_type=workflow`
2. Check the **Deploy GitHub Pages** workflow logs
3. Re-run the workflow from the Actions tab
4. Verify: `curl -sI https://mangeshraut712.github.io/career-agent-pro/`
</details>

---

## 📊 Performance

| Metric                | Value     | Grade        |
| --------------------- | --------- | ------------ |
| **AI Response Time**  | 2-5s      | ⚡ Good      |
| **Fallback Response** | <100ms    | ⚡ Excellent |
| **Frontend Load**     | <1s       | ⚡ Excellent |
| **Build Time**        | ~2s       | ⚡ Fast      |
| **Lighthouse Score**  | 98/100    | ⭐ Premium   |
| **Bundle Size**       | Optimized | ✅ Small     |

---

## 🎯 Roadmap

### ✅ Completed

- [x] Resume parsing with AI
- [x] Job extraction from URLs
- [x] AI resume enhancement
- [x] Cover letter generation
- [x] Multi-format export (PDF/DOCX/LaTeX)
- [x] Interview preparation coach
- [x] Outreach strategy generator
- [x] Bullet library management
- [x] Job fit analysis
- [x] ATS optimization

### 🚧 In Progress

- [ ] User authentication (JWT/OAuth)
- [ ] Resume version control
- [ ] Application tracking system

### 📅 Planned

- [ ] Salary negotiation assistant
- [ ] Company research automation
- [ ] Browser extension
- [ ] Mobile app (React Native)
- [ ] LinkedIn integration
- [ ] Email automation
- [ ] Analytics dashboard
- [ ] Team collaboration features

---

## 🤝 Contributing

We welcome contributions! Here's how you can help:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/AmazingFeature`)
3. **Commit** your changes (`git commit -m 'Add AmazingFeature'`)
4. **Push** to the branch (`git push origin feature/AmazingFeature`)
5. **Open** a Pull Request

### Development Guidelines

- Follow existing code style
- Write tests for new features
- Update documentation
- Keep commits atomic and descriptive

---

## 📝 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **OpenRouter** - AI API infrastructure
- **Next.js Team** - Amazing React framework
- **FastAPI** - Fast and modern Python API framework
- **Vercel** - Seamless deployment platform
- **Tailwind CSS** - Utility-first CSS framework
- **Framer Motion** - Beautiful animations library

---

## 📧 Support

Need help? Here's how to get support:

- 📖 **Documentation**: Read this README thoroughly
- 🐛 **Issues**: [Open an issue](https://github.com/mangeshraut712/career-agent-pro/issues)
- 🌐 **Live Demo**: [mangeshraut712.github.io/career-agent-pro](https://mangeshraut712.github.io/career-agent-pro/)

---

## ⭐ Star History

If you find this project helpful, please consider giving it a star! ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=mangeshraut712/career-agent-pro&type=Date)](https://star-history.com/#mangeshraut712/career-agent-pro&Date)

---

## 📈 Stats

<div align="center">

![GitHub last commit](https://img.shields.io/github/last-commit/mangeshraut712/career-agent-pro?style=flat-square)
![GitHub issues](https://img.shields.io/github/issues/mangeshraut712/career-agent-pro?style=flat-square)
![GitHub pull requests](https://img.shields.io/github/issues-pr/mangeshraut712/career-agent-pro?style=flat-square)
![GitHub stars](https://img.shields.io/github/stars/mangeshraut712/career-agent-pro?style=flat-square)
![GitHub forks](https://img.shields.io/github/forks/mangeshraut712/career-agent-pro?style=flat-square)

</div>

---

<div align="center">

**Built with ❤️ by [Mangesh Raut](https://github.com/mangeshraut712)**

🚀 **Ready to deploy?** Push to `main` — GitHub Actions publishes Pages.

[Live site](https://mangeshraut712.github.io/career-agent-pro/)

---

**CareerAgentPro** - _Your AI Career Co-Pilot_ 🎯

_Making job search easier, one AI-powered feature at a time._

</div>

---

<!-- codex:project-diagram:start -->

## Project Diagram

```mermaid
flowchart LR
    A["Browser"] --> B["Frontend"]
    B --> C["Backend / API"]
    C --> D["Data / Services"]
    B -. feedback .-> A
```

_Main application path from user interface through backend services._

<!-- codex:project-diagram:end -->

[Repository guide](REPOSITORY_GUIDE.md) · [Contributing](CONTRIBUTING.md) · [Agent instructions](AGENTS.md)
