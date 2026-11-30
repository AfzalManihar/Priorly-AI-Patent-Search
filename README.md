# 🔬 Priorly: AI-Powered Patent Prior-Art Search Engine

<p align="center">
  <strong>Search Beyond Keywords. Discover Relevant Prior Art.</strong>
</p>

<p align="center">
  An explainable, hybrid patent retrieval system that turns patent claims into technical elements, searches by keywords and semantic meaning, fuses the candidate rankings, and shows relevant passages with claim-element coverage and ranking insights. Every stage is measured against examiner citations.
</p>

<p align="center">
  <a href="https://priorly-ai-patent-search.vercel.app/wake.html">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Try_Priorly-2563EB?style=for-the-badge" alt="Live Demo">
  </a>
  <a href="https://github.com/AfzalManihar/Priorly-AI-Patent-Search">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Qdrant-Vector_DB-DC244C" alt="Qdrant">
  <img src="https://img.shields.io/badge/BGE-Embeddings_%26_Reranking-6C47A6" alt="BGE">
  <img src="https://img.shields.io/badge/Groq-LLM-orange" alt="Groq">
  <img src="https://img.shields.io/badge/Hybrid-Retrieval-2563EB" alt="Hybrid Retrieval">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

---

## 📌 Overview

Patent prior-art research is hard because technically similar inventions are often described in completely different words.

Keyword search can miss relevant documents when the wording differs. Semantic search finds conceptual similarity but can overlook exact technical terms and identifiers.

**Priorly** tackles this with a multi-stage patent search pipeline. Paste a patent claim and it goes through:

- Technical claim decomposition.
- Keyword retrieval with BM25.
- Semantic dense-vector retrieval.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- Claim-element coverage analysis.
- Passage highlighting and ranking explanations.

The goal is not just to return similar documents, but to make retrieval **transparent and measurable**.

> Priorly is a research-assistance tool. Its results are not legal determinations of patent validity, patentability, infringement, or freedom to operate.

## 🖥️ Live Demo

**👉 [Open the live demo](https://priorly-ai-patent-search.vercel.app/wake.html)**

> ⏳ The backend sleeps when idle, so the **first load can take 2 to 3 minutes** while it wakes up. After that, searches run normally.

To run it yourself, see [Installation and Setup](#️-installation-and-setup).

## 🎯 Project Goals

- Improve patent discovery beyond exact keyword matching.
- Combine lexical and semantic retrieval.
- Make retrieval decisions easy to inspect.
- Evaluate honestly against examiner-citation relationships.
- Provide a practical interface for patent research workflows.
- Keep the system modular so each stage can be measured and improved.

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔍 Claim-Based Search | Search using natural-language patent claims. |
| 🧩 Claim Decomposition | Break complex claims into smaller technical elements. |
| 🔤 BM25 Retrieval | Retrieve documents using technical keyword relevance. |
| 🧠 Dense Retrieval | Find conceptually similar passages using embeddings. |
| 🔀 Hybrid Retrieval | Combine lexical and semantic rankings with RRF. |
| 🎯 Cross-Encoder Reranking | Reassess and reorder candidate passages. |
| 💡 HyDE Query Enhancement | Hypothetical-document-based semantic retrieval. |
| 📍 Passage Highlighting | Highlight matching technical content. |
| 🧩 Element Coverage | Show which claim elements appear in retrieved passages. |
| 🔎 Ranking Trace | Expose the retrieval and ranking signals. |
| 🤖 AI Explanations | Contextual explanations using the configured LLM. |
| 💾 Search History | Store and revisit previous searches. |
| 📄 PDF Reports | Downloadable patent-search reports. |
| 📊 Benchmark Dashboard | Inspect retrieval evaluation results. |
| 📥 CSV Export | Export supported report and benchmark data. |
| ⚙️ Configurable Backends | Switch between offline and model-backed components. |
| 🛡️ Guardrails | Prompt-injection screening, output checks, rate limits. |

Feature availability depends on the active configuration, corpus, and connected services.

## 🏗️ System Architecture

Each stage has a separate responsibility, which makes the pipeline easy to evaluate, debug, and improve.

```text
Patent Claim
   │
   ▼
Input Validation + Guardrails
   │
   ▼
Claim Decomposition  →  Technical Claim Elements
   │
   ▼
Query Enhancement (HyDE)
   │
   ├────────────► BM25 Retrieval ───────┐
   │                                    ▼
   └────────────► Dense Retrieval ──► Candidate Pool
                  (BGE + Qdrant)          │
                                          ▼
                              Reciprocal Rank Fusion
                                          │
                                          ▼
                              Cross-Encoder Reranking
                                          │
                                          ▼
                               Ranked Patent Passages
                  ┌───────────┬───────────┼────────────┐
                  ▼           ▼           ▼            ▼
            Element      Passage      Ranking       AI-assisted
            Coverage   Highlighting     Trace       Explanation
                  └───────────┴───────────┴────────────┘
                                          │
                                          ▼
                       Research Results → Saved Reports → PDF / CSV
```

### How the Pipeline Works

**1. Claim Decomposition.** The claim is split into smaller technical elements so the system can search for individual concepts instead of relying only on the original sentence.

**2. Query Enhancement (HyDE).** Hypothetical Document Embeddings generate an expanded technical description to support semantic retrieval.

**3. Lexical Retrieval (BM25).** Finds passages with the relevant technical terminology and preserves exact keyword matches.

**4. Dense Retrieval (BGE + Qdrant).** BGE converts patent passages into vectors, and Qdrant retrieves candidates by similarity.

**5. Reciprocal Rank Fusion (RRF).** Merges lexical and semantic rankings into one candidate list.

**6. Cross-Encoder Reranking.** A BGE cross-encoder scores candidate relevance more directly and reorders the passages.

**7. Result Analysis.** The app presents patent information, matching passages, claim-element coverage, ranking signals, and AI explanations.

## 🧠 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and retrieval logic |
| FastAPI | Backend API framework |
| HTML, CSS, JavaScript | Frontend application |
| Sentence Transformers | Embedding and reranking integration |
| BGE | Dense embeddings and cross-encoder reranking |
| Qdrant | Vector database |
| BM25 | Lexical information retrieval |
| TF-IDF | Lightweight offline retrieval backend |
| Reciprocal Rank Fusion | Hybrid ranking |
| Groq | LLM inference |
| SQLite | Application persistence and caching |
| Pydantic | Configuration and data validation |
| Pytest | Automated testing |
| Docker | Containerized application support |
| GitHub Actions | Continuous integration |

### Model Configuration

| Component | Model / Backend |
|---|---|
| Dense Embeddings | `BAAI/bge-base-en-v1.5` |
| Cross-Encoder Reranker | `BAAI/bge-reranker-base` |
| LLM Provider | Groq |
| Preferred LLM Model | `openai/gpt-oss-20b` |
| Vector Store | Qdrant |

The actual model selection is controlled by environment configuration.

## 🔌 Offline and Real Backends

Priorly supports lightweight offline backends as well as model-backed retrieval.

| Configuration | Offline Backend | Real Backend |
|---|---|---|
| `DENSE_BACKEND` | `tfidf` | `bge` |
| `RERANK_BACKEND` | `lexical` | `bge` |
| `LLM_BACKEND` | `heuristic` | `groq` |

**Offline mode** uses TF-IDF instead of BGE embeddings, lexical scoring instead of the cross-encoder, and rule-based decomposition with templated explanations instead of live LLM calls. It is useful for development and automated tests, and should not be read as full semantic retrieval.

**Real model mode** enables BGE embeddings, Qdrant retrieval, BGE cross-encoder reranking, and Groq-based decomposition, query enhancement, and explanations. It needs the right dependencies, model downloads, hardware, and provider configuration.

## 📚 Patent Data and Benchmarking

Priorly is evaluated against prior-art relationships, including examiner-cited patent references.

### Why Examiner Citations?

They give a real relevance signal drawn from patent examination records instead of hand-invented examples.

However, examiner citations are incomplete. A patent that was not cited is not necessarily irrelevant.

**Benchmark scores therefore measure retrieval against the available citation ground truth, not absolute patent-relevance accuracy.**

### Evaluation Leakage Controls

- A query patent must not appear in its own retrieved results.
- Retrieved patents must satisfy the configured earlier-year restriction.
- Development data is used for tuning.
- Validation data is used for model and configuration selection.
- Test data is reserved for final reporting and was run once.

## 📊 Evaluation Metrics

| Metric | Purpose |
|---|---|
| Precision@K | Relevant documents among the top K results. |
| Recall@K | How many known relevant documents are retrieved. |
| MRR | Position of the first relevant result. |
| nDCG@K | Ranking quality with position-sensitive relevance. |
| Bootstrap Confidence Intervals | Uncertainty around measured metrics. |

The pipeline supports comparisons across dense retrieval, hybrid retrieval, reranking, and configurable stage skipping, on development, validation, and test splits.

## 📈 Measured Retrieval Results

Results below use the real patent corpus and examiner-citation ground truth. They are subset measurements, not results across the complete dataset.

### Development split (20 queries, Decompose + HyDE run)

| Run | Dense Recall@10 (95% CI) | Hybrid Recall@10 (95% CI) | Hybrid + rerank Recall@10 (95% CI) | + Decompose/HyDE Recall@10 (95% CI) | Precision@10 (Dense / Hybrid / Hybrid+rerank / Decompose+HyDE) | MRR (Dense / Hybrid / Hybrid+rerank / Decompose+HyDE) |
|---|---:|---:|---:|---:|---:|---:|
| DEV, 20 queries; Groq `openai/gpt-oss-120b`; `llm_layers_skipped=False`; degraded count 0 | 0.12 [0.01, 0.28] | 0.11 [0.0, 0.27] | 0.11 [0.0, 0.27] | 0.10 [0.0, 0.25] | 0.02 / 0.01 / 0.01 / 0.01 | 0.09 / 0.07 / 0.03 / 0.04 |

All four confidence intervals overlap, so there is no measurable improvement at n=20. This run is not comparable with the 60-query DEV table below (different n).

### Development split (60 queries)

| Retrieval stage | Recall@10 | 95% CI | Precision@10 | MRR |
|---|---:|---:|---:|---:|
| Dense only | 0.1453 | 0.0763 to 0.2283 | 0.0400 | 0.1455 |
| Hybrid (BM25 + RRF) | 0.1352 | 0.0712 to 0.2086 | 0.0467 | 0.1638 |
| Hybrid + cross-encoder rerank | 0.1118 | 0.0522 to 0.1860 | 0.0350 | 0.1056 |

### Test split (40 queries, run once)

| Retrieval stage | Recall@10 | 95% CI | Precision@10* | MRR* |
|---|---:|---:|---:|---:|
| Dense only | 0.1001 | 0.0323 to 0.1795 | 0.03 | 0.17 |
| Hybrid (BM25 + RRF) | 0.1113 | 0.0426 to 0.1924 | 0.04 | 0.15 |
| Hybrid + cross-encoder rerank | 0.0976 | 0.0300 to 0.1767 | 0.03 | 0.10 |

*Test precision and MRR are shown at the two-decimal precision printed by the evaluation output.

### Interpretation and Limitations

- **Corpus:** 5,803 patents (5,799 with claims), 123,901 chunks, no description paragraphs, years 1976 to 2017.
- **Queries:** 941 total (376 DEV, 185 VAL, 380 TEST). Reported DEV and TEST results use subsets of 60 and 40 queries.
- **Reranker:** top 20 candidates, 3 passages per patent.
- Examiner citations are incomplete relevance labels, so scores are lower bounds.
- **All reported 95% Recall@10 confidence intervals overlap. No measurable difference between stages is established, and these results do not support a claim that reranking improves retrieval.**
- The 60-query DEV and 40-query TEST tables use configurations without claim decomposition or HyDE.
- The TEST split was run once and is frozen. Do not regenerate or tune against it.

> I would rather report an honest, measured result than a polished claim. The value of this project is the evaluation harness that makes such conclusions possible.

## 📄 Reports and Data Management

| Capability | Description |
|---|---|
| Search History | Store and retrieve previous searches. |
| Saved Reports | Save selected patent-search results. |
| PDF Export | Generate downloadable PDF reports. |
| CSV Export | Export report and benchmark information. |
| SQLite Storage | Persist application records and LLM cache. |
| Search Deletion | Delete an individual stored search. |
| Data Erasure | Clear stored application data through the deletion workflow. |

## ⚙️ Installation and Setup

### Requirements

- Python 3.10 or newer, and Git.
- Windows, macOS, or Linux.
- Enough RAM and disk for the selected models and patent data.
- Docker only for the containerized workflow.
- A Groq API key only when using the Groq backend.

### 1. Clone the Repository

```bash
git clone https://github.com/AfzalManihar/Priorly-AI-Patent-Search.git
cd Priorly-AI-Patent-Search
```

### 2. Create the Environment

**Recommended:**

```bash
make setup
```

**Windows PowerShell alternative:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements-dev.txt
```

### 3. Start Priorly

```bash
make serve
```

Open `http://localhost:8000`.

| Page | URL |
|---|---|
| Landing Page | `http://localhost:8000/` |
| Search Workspace | `http://localhost:8000/app.html` |
| API Documentation | `http://localhost:8000/docs` |

### 4. Run Automated Tests

```bash
make test
```

### 5. Run the Benchmark

```bash
make eval
```

### 6. Run with Docker

```bash
docker compose up --build
```

The Docker workflow runs the application with its configured Qdrant service.

## ⚙️ Configuring Real Models

Install the ML dependencies:

```bash
make setup-ml
```

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Configure `.env`:

```dotenv
DENSE_BACKEND=bge
RERANK_BACKEND=bge
LLM_BACKEND=groq

GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-20b

EMBED_MODEL=BAAI/bge-base-en-v1.5
RERANK_MODEL=BAAI/bge-reranker-base

QDRANT_URL=:memory:
```

For a persistent local Qdrant server:

```dotenv
QDRANT_URL=http://localhost:6333
```

```bash
docker run -p 6333:6333 qdrant/qdrant
```

**Important:** Real model mode can require model downloads, RAM, disk space, internet access, and provider quota. Never commit `.env` or real API keys.

## 🧪 Testing and Verification

Automated tests cover:

- Retrieval pipeline components and claim decomposition.
- API endpoints, error handling, search validation, and rate limiting.
- Server-sent event streaming.
- Report generation and export.
- Application settings and Qdrant retrieval code paths.
- Ingestion and query-building workflows.
- Evaluation metrics and leakage controls.
- Guardrails and production-oriented behaviour.

```bash
make test    # run the test suite
make check   # additional checks
```

| Test Type | What It Validates |
|---|---|
| Unit Tests | Individual application components. |
| Mocked Integration Tests | Application logic against simulated dependencies. |
| Offline Pipeline Tests | Retrieval stages using offline backends. |
| Real Model Tests | Actual inference with the selected models. |
| Real Corpus Evaluation | Retrieval against the configured real benchmark data. |

Passing mocked or offline tests alone does not prove live model inference or deployment health.

## 🛡️ Application Safety, Guardrails and Usage Controls

### 1. Prompt-Injection Protection

The Guardrails module (`backend/app/guardrails.py`) screens incoming claim text before it reaches retrieval and LLM processing. It checks for:

- Prompt injection and instruction overrides.
- System prompt extraction attempts.
- Role hijacking and impersonation.
- Fake instruction delimiters.
- Requests to reveal secrets.
- Multilingual instruction overrides.
- Hidden and unusual Unicode characters.

Blocked requests are rejected with HTTP `422` and the `guardrail_blocked` error code.

### 2. Model Output Protection

- Detection of internal canary-marker leakage.
- Rejection of responses that violate output safeguards.
- Sensitive-value redaction in logs.
- Untrusted patent content is never treated as trusted instructions.

These are an additional safety layer. They do not guarantee that every attack or model error is caught.

### 3. Safety Dashboard

| Capability | Description |
|---|---|
| Guardrail Policies | View configured input and output safeguards. |
| Attack Tester | Submit sample text and inspect the decision. |
| Self-Test | Run the guardrail test suite via `/api/guardrails/selftest`. |
| Event History | Inspect recent events via `/api/guardrails/events`. |
| Input Validation | Check text via `/api/guardrails/check`. |
| Log Redaction | Redact supported sensitive values from logs. |

### 4. LLM Token Accounting

Token usage returned by the Groq API is recorded and exposed through `GET /api/usage`, the sidebar usage meter, and the Observability dashboard (24-hour usage, task-level usage, cache savings, usage history).

### 5. Daily Token Limit

```dotenv
DAILY_TOKEN_LIMIT=200000
```

The application checks recorded consumption before a new LLM request and stops requests once the limit is reached. This is a pre-request check, not a strict provider-side reservation, so a request already in progress can exceed the limit.

## 📈 Observability

| Endpoint / Feature | Purpose |
|---|---|
| `GET /api/health` | Application health information. |
| `GET /api/metrics` | Application metrics. |
| Request Logs | Request identifiers, status, and timing. |
| Search Logs | Stage timings and degraded-stage information. |
| LLM Cache | Cache-related usage information. |

## 🔗 API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/search` | Execute patent search. |
| `POST` | `/api/search/stream` | Stream search progress and results. |
| `GET` | `/api/search/{id}` | Retrieve a stored search. |
| `DELETE` | `/api/search/{id}` | Delete a stored search. |
| `DELETE` | `/api/data?confirm=yes` | Delete stored data. |
| `GET` | `/api/benchmark` | Retrieve benchmark information. |
| `GET` | `/api/reports` | List saved reports. |
| `POST` | `/api/reports` | Save a report. |
| `GET` | `/api/reports/{id}/export.csv` | Export a report as CSV. |
| `GET` | `/api/reports/{id}/export.pdf` | Export a report as PDF. |
| `GET` | `/api/settings` | Retrieve application settings. |
| `PUT` | `/api/settings` | Update supported settings. |
| `GET` | `/api/health` | Health information. |
| `GET` | `/api/metrics` | Application metrics. |
| `GET` | `/api/usage` | LLM token usage. |

The interactive docs at `/docs` are the authoritative reference for routes and schemas.

## 📁 Project Structure

```text
priorly/
│
├── frontend/
│   ├── index.html
│   ├── app.html
│   ├── css/
│   └── js/
│       ├── api.js
│       ├── app.js
│       └── data.js
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── pipeline.py
│   │   ├── retrievers.py
│   │   ├── fusion.py
│   │   ├── rerank.py
│   │   ├── llm.py
│   │   ├── guardrails.py
│   │   ├── highlight.py
│   │   ├── report_pdf.py
│   │   ├── corpus.py
│   │   ├── config.py
│   │   ├── store.py
│   │   └── live_patent_search.py
│   │
│   ├── ingest/
│   ├── eval/
│   ├── tests/
│   └── requirements-dev.txt
│
├── docs/
│   └── PRD.md
│
├── .github/
│   └── workflows/
│
├── .env.example
├── Makefile
├── docker-compose.yml
├── Dockerfile
└── README.md
```

This is a representative layout. The actual repository tree is authoritative.

## 📋 Product Requirements Document

Requirements are documented in `docs/PRD.md`. See **Section 17** for requirement-to-code-and-test traceability and **Section 20** for implemented and outstanding requirements. Check implementation status against the current code and tests.

## ✅ Project Status

| Area | Status |
|---|---|
| FastAPI application | ✅ Implemented |
| Patent claim search pipeline | ✅ Implemented |
| Claim decomposition | ✅ Implemented |
| BM25 retrieval | ✅ Implemented |
| Dense retrieval (BGE + Qdrant) | ✅ Implemented |
| Reciprocal Rank Fusion | ✅ Implemented |
| Cross-encoder reranking | ✅ Implemented |
| AI-assisted explanations | ✅ Implemented |
| Passage highlighting and element coverage | ✅ Implemented |
| Search history, saved reports, PDF and CSV export | ✅ Implemented |
| Guardrails, token accounting, observability | ✅ Implemented |
| Benchmark evaluation on real corpus | ✅ Completed (results above) |
| Live demo deployment | ✅ Deployed |
| External live patent search | ⚠️ Not verified, not part of the demo |

## 🗺️ Roadmap

- Improve retrieval quality: the measured Recall@10 is low and no stage is measurably better yet.
- Try larger corpora and better indexing and chunking strategies.
- Test a fine-tuned or domain-specific reranker and embedding model.
- Expand verified patent-data coverage.
- Integrate a reliable, free public live-patent search source where access permits.
- Reduce demo cold-start time.

## ⚠️ Limitations and Responsible Use

- Search results are limited to the configured patent corpus (5,803 patents), which is not a complete or continuously updated patent database.
- Examiner citations are incomplete relevance ground truth.
- Similarity scores are not probabilities of patentability.
- A technically similar document is not automatically legally relevant prior art.
- AI-generated explanations can contain errors.
- The hosted demo has a cold start of 2 to 3 minutes on first load.
- Model performance depends on configuration, hardware, and provider availability.

Priorly supports research and discovery. It does not replace a registered patent professional or a legal assessment.

## 🙏 Acknowledgements

Built under the guidance of **Kartik Gupta Sir**. Thank you for the mentorship and for pushing me to measure the system properly instead of stopping at a demo.

## 👨‍💻 Author

**Afzal Manihar**

Interested in Data Science, Machine Learning, Generative AI, Agentic AI, and building practical AI-powered systems.

- 🌐 **Portfolio:** https://afzalmanihar.github.io
- 💻 **GitHub:** https://github.com/AfzalManihar
- 🔗 **LinkedIn:** https://www.linkedin.com/in/afzal-manihar-bb0183308/
- 🚀 **Live Demo:** https://priorly-ai-patent-search.vercel.app/wake.html
- 📦 **Repository:** https://github.com/AfzalManihar/Priorly-AI-Patent-Search

## 📄 License

See the `LICENSE` file in the repository for the applicable license.
