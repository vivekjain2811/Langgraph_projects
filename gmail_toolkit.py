from langgraph.prebuilt import ToolNode
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
load_dotenv()
class State(TypedDict):
    messages: Annotated[list, add_messages]
import os
# Initialize LLM
llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    temperature=0,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)
print(os.getenv("OPENROUTER_API_KEY"))
from langchain_community.agent_toolkits import GmailToolkit 
toolkit = GmailToolkit()
from langchain_community.tools.gmail.utils import (
    build_resource_service,
    get_gmail_credentials,
)

# Can review scopes here https://developers.google.com/gmail/api/auth/scopes
credentials = get_gmail_credentials(
    token_file="token.json",
    scopes=["https://mail.google.com/"],
    client_secrets_file="credentials.json",
)
api_resource = build_resource_service(credentials=credentials)
toolkit = GmailToolkit(api_resource=api_resource)
tools = toolkit.get_tools()
# For instance, readonly scope is 'https://www.googleapis.com/auth/gmail.readonly'

llm_with_tools=llm.bind_tools(tools)
def chatbot(state:State):
    return {"messages":[llm_with_tools.invoke(state["messages"])]}
def route_tools(state:State):
    messages=state["messages"]
    last_message=messages[-1]
    if hasattr(last_message,"tool_calls") and last_message.tool_calls:
        return "tools"
    return END
graph_builder=StateGraph(State)
graph_builder.add_node("chatbot",chatbot)
tool_node=ToolNode(tools=tools)
graph_builder.add_node("tools",tool_node)
graph_builder.add_edge(START,"chatbot")
graph_builder.add_conditional_edges("chatbot",route_tools)
graph_builder.add_edge("tools","chatbot")
graph=graph_builder.compile()
print("chatbot prepared")
while True:
    user_input=input("you ..")
    if user_input.lower() in ["quit","exit"]:
        print("Goodbye!")
        break
    
    response = graph.invoke({"messages": [{"role": "user", "content": user_input}]})
    last_message=response["messages"][-1]
    print(f"bot:{last_message.content}")

