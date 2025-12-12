from langgraph.prebuilt import ToolNode
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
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

# Initialize tools
tool = TavilySearch(max_results=2)
tools = [tool]
llm_with_tools = llm.bind_tools(tools)

# Define chatbot node - just invoke LLM, don't manually handle tools
def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# Define routing logic
def route_tools(state: State):
    """Route to tools if the last message has tool calls, otherwise end."""
    messages = state["messages"]
    last_message = messages[-1]
    
    # Check if there are tool calls
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

# Build graph
graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)

# Create tool node
tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)

# Add edges
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", route_tools)
graph_builder.add_edge("tools", "chatbot")  # After tools, go back to chatbot

# Compile graph
graph = graph_builder.compile()

# Main loop
print("Chatbot started. Type 'quit' or 'exit' to stop.")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["quit", "exit"]:
        print("Goodbye!")
        break
    
    # Invoke graph
    response = graph.invoke({"messages": [{"role": "user", "content": user_input}]})
    
    # Get the last message (AI's final response)
    last_message = response["messages"][-1]
    print(f"Bot: {last_message.content}")
