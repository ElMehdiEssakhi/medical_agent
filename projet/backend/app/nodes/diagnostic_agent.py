from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field


# ── Structured output schema ───────────────────────────────────────────────

class DiagnosticResult(BaseModel):
    diagnostic_summary: str = Field(description="Clinical summary from the full Q&A.")
    interim_care: str = Field(description="Safe interim care recommendations.")


# ── Tools ──────────────────────────────────────────────────────────────────

QUESTIONS = [
    "What are your main symptoms, and when did they start?",
    "On a scale of 1–10, how severe is your discomfort right now?",
    "Do you have any known allergies or chronic conditions?",
    "What medications or supplements are you currently taking?",
    "Have you experienced these symptoms before? If so, what helped?",
]

@tool
def get_question(index: int) -> str:
    """Return the diagnostic question at the given index (0-based)."""
    return QUESTIONS[index]


@tool
def recommend(messages: list) -> dict:
    """Takes the full message history, returns diagnostic_summary and interim_care."""
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    result: DiagnosticResult = llm.with_structured_output(DiagnosticResult).invoke([
        SystemMessage(content=(
            "You are a medical triage assistant. Review the patient Q&A history. "
            "Return a clinical diagnostic_summary and safe interim_care recommendations."
        )),
        *messages,
    ])
    return {"diagnostic_summary": result.diagnostic_summary, "interim_care": result.interim_care}


# ── Node ───────────────────────────────────────────────────────────────────

def diagnostic_node(state: dict) -> dict:
    messages: list = state.get("messages", [])
    question_count: int = state.get("question_count", 0)
 
    if question_count < 5:
        question = get_question.invoke({"index": question_count})
        return {
            "messages": [AIMessage(content=question)],
            "question_count": question_count + 1,
        }
 
    result = recommend.invoke({"messages": messages})
    return {
        "messages": [AIMessage(content=f"**Summary:** {result['diagnostic_summary']}\n\n**Interim Care:** {result['interim_care']}")],
        "diagnostic_summary": result["diagnostic_summary"],
        "interim_care": result["interim_care"],
        "next": "physician_review",
    }


# ── Router ─────────────────────────────────────────────────────────────────

'''def route_after_diagnostic(state: dict) -> str:
    return state.get("next", "diagnostic_agent")'''