from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from app.graph import graph

app = FastAPI()

class UserInput(BaseModel):
    message: str
    thread_id: str

@app.post("/chat")
def chat(body: UserInput):
    config = {"configurable": {"thread_id": body.thread_id}}
    state = graph.get_state(config)
    # if graph is interrupted (physician review), resume it
    if state.next == ("physician_review",):
        result = graph.invoke(Command(resume=body.message), config=config)
    else:
        result = graph.invoke(
            {"messages": [HumanMessage(content=body.message)]},
            config=config
        )

    state = graph.get_state(config)
    return {
        "response": result["messages"][-1].content,
        "done": state.values.get("final_report") is not None,
    }

#uvicorn app.api:app --reload        # terminal 1
