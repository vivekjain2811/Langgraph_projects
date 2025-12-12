from typing import Annotated 
from langchain_tavily import TavilySearch
from langchain_core.tools import tool 
from typing_extensions import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.types import Command,interrupt
from langchain_core.messages import ToolMessage
from IPython.display import Image, display
load_dotenv()
class State(TypedDict):
    messages:Annotated[list,add_messages]
graph_builder=StateGraph(State)
import os
llm=ChatOpenAI(
        model="openai/gpt-3.5-turbo",
        temperature=0,
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        )

@tool 
def human_assistance(query:str)->str:
    """
    Requests human assistance for queries the AI cannot answer.
    Pauses execution and waits for human input.
    """
    human_response=interrupt({"query":query})
    return human_response["data"]

# search_tool=TavilySearch(max_results=2)
tools=[human_assistance,] #serach-tool
llm_with_tools=llm.bind_tools(tools)
def chatbot(state:State):
    message=llm_with_tools.invoke(state["messages"])
    assert(len(message.tool_calls)<=1)
    return {"messages":[message]}
graph_builder.add_node("chatbot",chatbot)
tool_node=ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)
graph_builder.add_conditional_edges(
        "chatbot",
        tools_condition,


        )
graph_builder.add_edge("tools","chatbot")
graph_builder.add_edge(START,"chatbot")
memory=InMemorySaver()
graph=graph_builder.compile(checkpointer=memory)
config={"configurable":{"thread_id":"1"}}
img = graph.get_graph().draw_mermaid_png()
with open("graph.png", "wb") as f:
    f.write(img)
while True:
    user_input=input("you.....")
    if user_input.lower() in ["exit","quit"]:
        break
    result=graph.invoke({"messages":[{"role":"user","content":user_input}]},
                        config

                        )
    
    print(result)

    if graph.get_state(config).next == ("tools",):
        tool_call = graph.get_state(config).values["messages"][-1].tool_calls[0]
        human_response = input("enter sonmething : ")
        result = graph.invoke(
            {
                "messages" : [ToolMessage(content = human_response, tool_call_id = tool_call["id"])]
            },
            config,
        )
    ans=result["messages"][-1].content
    print(f"bot  ..{ans}")



