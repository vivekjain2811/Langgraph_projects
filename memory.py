from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool 
from langgraph.checkpoint.memory import InMemorySaver
memory = InMemorySaver()
load_dotenv()
class State(TypedDict):
    messages:Annotated[list,add_messages]
import os
llm=ChatOpenAI(
        model="openai/gpt-3.5-turbo",
        temperature=0,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        )
graph_builder=StateGraph(State)
def chatbot(state:State):
    return {"messages":[llm.invoke(state["messages"])]}
graph_builder.add_node("chatbot",chatbot)
graph_builder.add_edge(START,"chatbot")
graph_builder.add_edge("chatbot",END)
graph=graph_builder.compile(checkpointer=memory)
config={"configurable":{"thread_id":"1"}}
while True:
    user_input=input("you .. ")
    if user_input.lower() in ["exit","quit"]:
        break
    result=graph.invoke({"messages":[{"role":"user","content":user_input}]},
                        config

                        )
    ans=result["messages"][-1].content
    print(f"bot  ..{ans}")

