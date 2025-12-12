from langgraph.prebuilt import ToolNode
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langchain_experimental.utilities import PythonREPL
from langchain_core.tools import Tool
import os

load_dotenv()

class State(TypedDict):
    messages: Annotated[list, add_messages]

# Initialize LLM
llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    temperature=0,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# Tool 1: TavilySearch
search_tool = Tool(
    name="tavily_search",
    description="Search the web using Tavily API",
    func=TavilySearch(max_results=2).invoke,
)

# Tool 2: Calculator (wrap your function as a Tool)
def calculator_fn(query: str) -> str:
    try:
        result = eval(query)   
        return f" Answer: {result}"
    except:
        return "Error: Not a valid math expression"

calculator_tool = Tool(
    name="calculator",
    description="Evaluate simple math expressions. Input should be a valid math string like '2+2*3'.",
    func=calculator_fn,
)

# Tool 3: Python REPL
python_repl = PythonREPL()
python_repl_tool = Tool(
    name="python_repl",
    description="Execute Python code snippets and return output",
    func=python_repl.run,
)
tools = [search_tool, calculator_tool, python_repl_tool]
llm_with_tools = llm.bind_tools(tools)
def chatbot(state:State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}
tool_node = ToolNode(tools=tools)
def route_tools(state: State):
    """If assistant requested a tool, go to tools node, else end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:

        return "tools"
    return END
graph_builder = StateGraph(State)

graph_builder.add_node("chatbot", chatbot)

tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", route_tools)
graph_builder.add_edge("tools", "chatbot")
graph = graph_builder.compile()
print(" Chatbot started. Type 'quit' or 'exit' to stop.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["quit", "exit", "q"]:
        print("Goodbye!")
        break

    # Run through graph
    response = graph.invoke({"messages": [{"role": "user", "content": user_input}]})

    # Get assistant's last message
    last_message = response["messages"][-1]
    print("Assistant:", last_message.content)
