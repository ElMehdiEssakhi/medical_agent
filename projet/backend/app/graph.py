from langgraph.graph import StateGraph,START,END
from app.state import MedicalState
from app.nodes.diagnostic_agent import diagnostic_node
from app.nodes.report_agent import report_agent_node
from app.nodes.physician_review import physician_review_node
from dotenv.ipython import load_dotenv
from langgraph.checkpoint.memory import MemorySaver


load_dotenv(override=True)
builder = StateGraph(MedicalState)

def supervisor_node(state: MedicalState) -> dict:
    return state.get("next", "diagnostic_agent")

builder.add_node("diagnostic_agent",diagnostic_node)
builder.add_node("physician_review",physician_review_node)
builder.add_node("report_agent",report_agent_node)

builder.set_entry_point("diagnostic_agent")
builder.add_conditional_edges(
    "diagnostic_agent",
    supervisor_node,
    {
        "diagnostic_agent": END,
        "physician_review": "physician_review",
    }
)
builder.add_edge("physician_review", "report_agent")
builder.add_edge("report_agent", END)

graph = builder.compile(checkpointer=MemorySaver(), interrupt_before=["physician_review"])