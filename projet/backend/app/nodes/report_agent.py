from langchain_core.messages import SystemMessage, HumanMessage
from app.state import MedicalState
from langchain_groq import ChatGroq



REPORT_SYSTEM_PROMPT = SystemMessage(content=(
    "You are an expert medical scribe. Your job is to synthesize triage data "
    "and physician notes into a formal, professional clinical report.\n\n"
    "CRITICAL: Format your output strictly in Markdown. Use clear headings (`###`), "
    "bullet points, and bold text. This report will be converted directly into a PDF, "
    "so the formatting must be pristine.\n\n"
    "Include the following sections:\n"
    "1. Patient Presentation\n"
    "2. Preliminary AI Assessment\n"
    "3. Physician Orders & Treatment Plan\n"
    "4. Next Steps / Follow-up"
))

def report_agent_node(state: MedicalState) -> dict:
    
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    # 1. Grab the structured data from the state
    summary = state.get("diagnostic_summary", "No summary recorded.")
    ai_care = state.get("interim_care", "No interim care recorded.")
    
    # If the doctor hit "resume" without typing anything, handle it gracefully
    doc_notes = state.get("physician_treatment", "No manual physician override provided. Standard care applies.")

    # 2. Package it into a single clean message for the LLM
    data_payload = HumanMessage(content=(
        f"Please generate the final clinical report.\n\n"
        f"--- DATA --- \n"
        f"DIAGNOSTIC SUMMARY: {summary}\n"
        f"AI INTERIM CARE: {ai_care}\n"
        f"PHYSICIAN NOTES: {doc_notes}\n"
    ))

    # 3. Generate the report
    response = llm.invoke([REPORT_SYSTEM_PROMPT] + state["messages"] + [data_payload])

    # 4. Save to state and tell the Supervisor to finish the graph
    return {
        "messages": [response],
        "final_report": response.content,
        "next": "FINISH"
    }