# Research Studio

An AI-powered research assistant that turns a topic into a structured, source-backed report. LangGraph coordinates a team of AI analysts, Tavily supplies live web results, Groq provides the language models, and a React dashboard lets you review the analyst team before research begins.

## Features

- **AI analyst team:** Creates up to five analyst personas focused on different aspects of a topic.
- **Human review:** Approve the proposed team or provide feedback to revise it before interviews start.
- **Web research:** Analysts gather current information with Tavily and use it to build report sections with citations.
- **Structured report:** Combines an introduction, insights, conclusion, and source list into a downloadable Markdown report.
- **Research dashboard:** React and Vite frontend backed by a FastAPI API.

## Workflow

```mermaid
flowchart TD
    A[Research topic] --> B[Create analyst team]
    B --> C{Human review}
    C -->|Revise| B
    C -->|Approve| D[Parallel analyst interviews]
    D --> E[Tavily web search]
    E --> F[Write research sections]
    F --> G[Compile final report]
```

## Tech Stack

- Python, FastAPI, and Uvicorn
- LangGraph and LangChain
- Groq API for language models
- Tavily Search API for web research
- React and Vite

## Getting Started

### Prerequisites

- Python 3.12+
- Node.js 20+ and npm
- A [Groq API key](https://console.groq.com/keys)
- A [Tavily API key](https://app.tavily.com/)

### 1. Clone the repository

```bash
git clone https://github.com/mohamedhazem889/LangGraph-Multi-Model-Research-Agent.git
cd LangGraph-Multi-Model-Research-Agent
```

### 2. Set up the backend (Windows PowerShell)

From the project root, create a virtual environment and install the Python dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your API keys to `.env`:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Start the backend from the project root:

```powershell
python -m uvicorn main:app --port 8000
```

### 3. Set up the frontend

Open a second terminal at the project root:

```powershell
cd frontend
npm install
npm run dev
```

### 4. Open the application

- Dashboard: http://localhost:5173
- API documentation: http://localhost:8000/docs

Enter a research topic, choose the number of analysts, and review the proposed team. Approve the analysts to start research, or provide feedback to revise them. When the report is ready, view it in the dashboard or download it as Markdown.

## Configuration

The model defaults are set in `research_assistant.py` and can be overridden with these optional environment variables:

| Variable | Default |
| --- | --- |
| `GROQ_PLANNER_MODEL` | `openai/gpt-oss-20b` |
| `GROQ_RESEARCH_MODEL` | `qwen/qwen3.8-27b` |
| `GROQ_WRITER_MODEL` | `openai/gpt-oss-120b` |

The frontend uses `http://localhost:8000` for the API by default. Set `VITE_API_URL` in the frontend environment to use a different API URL.

## Limitations

- Research jobs and LangGraph checkpoints are held in memory. Restarting the backend clears active sessions and reports.
- Run a single backend process because the job store and checkpointer are process-local.
- Progress updates are phase-level; individual analyst interviews are not streamed live.
- Valid API credentials and available Groq models are required to run research.
- The app does not include authentication and is intended for local development.
- Keep `.env` and API keys private; never commit credentials.
