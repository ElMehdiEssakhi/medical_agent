from langgraph.types import interrupt
from app.state import MedicalState

def physician_review_node(state: MedicalState) -> dict:
    # 1. The graph pauses right here and waits for human input
    doctor_notes = interrupt({
        "diagnostic_summary": state["diagnostic_summary"],
        "interim_care": state["interim_care"],
        "prompt": "Please review and provide your treatment plan:",
    })
    
    # 2. When the graph resumes, it injects the human's answer into this variable
    return {
        "physician_treatment": doctor_notes,
        "next": "report_agent"
    }