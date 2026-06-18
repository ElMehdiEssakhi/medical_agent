# 🏥 Medical Triage Agent — v0.1.0

> **First version.** This is an early prototype of an AI-powered medical triage system built with LangGraph, FastAPI, and Streamlit. Expect rough edges.

---

## What It Does

A multi-agent pipeline that guides a patient through a structured intake interview, generates an AI-powered diagnostic summary and interim care recommendations, routes to a physician for review, then produces a formal clinical report.

```
Patient → Diagnostic Agent (5 questions) → Physician Review (human-in-the-loop) → Report Agent → PDF-ready Report
```

---

## Architecture

### Stack
- **LangGraph** — stateful multi-agent graph with checkpointing and human-in-the-loop interrupts
- **LangChain + Anthropic/Groq** — LLM calls for recommendations and report generation
- **FastAPI** — REST backend exposing the graph
- **Streamlit** — chat UI for the patient and physician

### Project Structure

```
project/
├── backend/
│   ├── app/
│   │   ├── api.py              # FastAPI endpoints
│   │   ├── graph.py            # LangGraph graph definition
│   │   ├── state.py            # MedicalState TypedDict
│   │   └── nodes/
│   │       ├── diagnostic_agent.py   # Interview + recommend
│   │       ├── physician_review.py   # Human interrupt
│   │       └── report_agent.py       # Final report generation
└── frontend/
    └── frontend.py             # Streamlit chat UI
```

### Graph Flow

```
START → diagnostic_agent ──(next="diagnostic_agent")──→ END (waits for next user message)
                         ──(next="physician_review")──→ physician_review (interrupted)
                                                              ↓
                                                        report_agent → END
```

---

## Nodes

### `diagnostic_agent`
- Calls `get_question(index)` to fetch questions one at a time
- Tracks progress via `question_count` in state
- After 5 answers, calls `recommend(messages)` which uses an LLM with structured output to return both `diagnostic_summary` and `interim_care` in one shot
- Routes to `physician_review` when done, otherwise ends and waits for the next user message

### `physician_review`
- Uses LangGraph's `interrupt()` to pause the graph
- The doctor's notes are injected via `Command(resume=...)` on the next invoke
- Saves input to `physician_treatment` in state

### `report_agent`
- Passes the full message history + structured state fields to an LLM
- System prompt instructs Markdown formatting suitable for PDF conversion
- Saves the final report to `final_report` in state

---

## State

```python
class MedicalState(TypedDict, total=False):
    messages: Annotated[list, add_messages]  # full conversation history
    next: Literal["diagnostic_agent", "physician_review", "report_agent", "FINISH"]
    question_count: int
    interim_care: str
    diagnostic_summary: str
    physician_treatment: str
    final_report: str
```

---

## API

### `POST /chat`

```json
{
  "message": "I have a headache and fever since yesterday",
  "thread_id": "patient-123"
}
```

**Response:**
```json
{
  "response": "On a scale of 1–10, how severe is your discomfort right now?",
  "done": false
}
```

`done` is `true` only when `final_report` is populated in state — not when the graph temporarily hits `END` between questions.

The same endpoint handles both patient messages and physician resume — the backend detects the interrupt state via `graph.get_state()` and routes accordingly.

---

## Setup

### Prerequisites
- Python 3.11+
- API keys: `ANTHROPIC_API_KEY` and/or `GROQ_API_KEY`

### Install

```bash
# from project root
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux

pip install langgraph langchain-anthropic langchain-groq fastapi uvicorn streamlit requests python-dotenv
```

### Environment

Create a `.env` file in `backend/`:

```env
ANTHROPIC_API_KEY=sk-...
GROQ_API_KEY=gsk_...
```

### Run

```bash
# Terminal 1 — backend
cd backend
uvicorn app.api:app --reload

# Terminal 2 — frontend
cd frontend
streamlit run frontend.py
```

---

## Known Limitations (v0.1.0)

- `MemorySaver` checkpointer is in-memory only — state is lost on server restart
- No authentication — anyone with the `thread_id` can access a session
- Physician review uses the same chat UI as the patient — no role separation yet
- No PDF export of the final report (Markdown is generated, conversion is manual)
- Questions are hardcoded — no dynamic question generation based on symptoms
- No input validation on patient answers

---

## Roadmap

- [ ] Persistent checkpointer (PostgreSQL / Redis)
- [ ] Separate physician dashboard UI
- [ ] Automatic PDF generation from the final report
- [ ] Dynamic follow-up questions based on patient answers
- [ ] Auth and session management
- [ ] Streaming responses in the UI