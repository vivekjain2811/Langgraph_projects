from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

# Load Hugging Face token from .env
load_dotenv()
token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
if not token:
    raise ValueError("Hugging Face token not found. Please set HUGGINGFACEHUB_ACCESS_TOKEN in your .env")

# Define chatbot state
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Create StateGraph
graph_builder = StateGraph(State)

# Initialize Hugging Face model
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",  # you can change to any Hugging Face instruct model
    huggingfacehub_api_token=token,
    max_new_tokens=512,
    temperature=0.7,
)
model = ChatHuggingFace(llm=llm)

# Define chatbot node
def chatbot(state: State):
    return {"messages": [model.invoke(state["messages"])]}

# Add node to graph
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# Compile the graph
graph = graph_builder.compile()

# Function to stream responses
def stream_graph_updates(user_input: str):
    for event in graph.stream({"messages": [{"role": "user", "content": user_input}]}):
        for value in event.values():
            print("Assistant:", value["messages"][-1].content)

# Run chatbot
while True:
    try:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        stream_graph_updates(user_input)
    except:
        # fallback for environments without input()
        user_input = "Hello, tell me about Hugging Face models!"
        print("User:", user_input)
        stream_graph_updates(user_input)
        break

