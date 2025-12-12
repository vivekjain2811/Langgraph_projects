from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.schema import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# *****************define state****************************
class State(TypedDict):
    messages: Annotated[list, add_messages]
    notes: list

#******create graph*********
graph_builder = StateGraph(State)

#***************Load LLM********************
llm = ChatOpenAI(
    model_name="gpt-4o-mini",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",  # Fixed URL
    temperature=0
)

def decide_route(state: State):
    """Route to appropriate function based on user input"""
    last_message = state["messages"][-1].content.lower()
    
    if last_message.startswith("add note:"):
        return "add_note"
    elif last_message.startswith("show my notes"):
        return "list_notes"
    elif last_message.startswith("summarize my notes"):
        return "summarize_notes"
    elif last_message.startswith("find notes about"):
        return "search_notes"
    else:
        return "chat"

def chat_node(state: State):
    """Handle general chat functionality"""
    # Convert messages to proper format for LLM
    messages_for_llm = []
    for m in state["messages"]:
        if isinstance(m, dict):
            if m["role"] == "user":
                messages_for_llm.append(HumanMessage(content=m["content"]))
            elif m["role"] == "assistant":
                messages_for_llm.append(AIMessage(content=m["content"]))
        else:
            messages_for_llm.append(m)
    
    # Use invoke instead of calling directly
    response = llm.invoke(messages_for_llm)
    
    # Return properly formatted message
    return {"messages": [AIMessage(content=response.content)]}

def add_note_node(state: State):
    """Add a note to the notes list"""
    last_message = state["messages"][-1].content
    note = last_message.replace("Add Note:", "").strip()
    
    # Initialize notes list if it doesn't exist
    if "notes" not in state or state["notes"] is None:
        state["notes"] = []
    
    state["notes"].append(note)
    reply = AIMessage(content=f"Note added: {note}")
    return {"messages": [reply], "notes": state["notes"]}

def list_notes_node(state: State):
    """List all notes"""
    notes = state.get("notes", [])
    if notes:
        notes_text = "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes))
    else:
        notes_text = "You have no notes."
    
    reply = AIMessage(content=notes_text)
    return {"messages": [reply]}

def summarize_notes_node(state: State):
    """Summarize all notes using LLM"""
    notes = state.get("notes", [])
    if not notes:
        summary = "You have no notes to summarize."
    else:
        prompt = [HumanMessage(content="Summarize the following notes:\n" + "\n".join(notes))]
        response = llm.invoke(prompt)
        summary = response.content
    
    reply = AIMessage(content=summary)
    return {"messages": [reply]}

def search_notes_node(state: State):
    """Search notes based on query"""
    last_message = state["messages"][-1].content
    query = last_message.replace("Find notes about", "").strip()
    notes = state.get("notes", [])
    
    if not notes:
        result = "You have no notes to search."
    else:
        prompt = [HumanMessage(content=f"Find the most relevant notes about '{query}' from the following:\n" + "\n".join(notes))]
        response = llm.invoke(prompt)
        result = response.content
    
    reply = AIMessage(content=result)
    return {"messages": [reply]}

# Add nodes to graph
graph_builder.add_node("chat", chat_node)
graph_builder.add_node("add_note", add_note_node)
graph_builder.add_node("list_notes", list_notes_node)
graph_builder.add_node("summarize_notes", summarize_notes_node)
graph_builder.add_node("search_notes", search_notes_node)

# Add conditional edges
graph_builder.add_conditional_edges(
    START,
    decide_route,
    {
        "chat": "chat",
        "add_note": "add_note",
        "list_notes": "list_notes", 
        "summarize_notes": "summarize_notes",
        "search_notes": "search_notes"
    }
)

# Add edges to END
graph_builder.add_edge("chat", END)
graph_builder.add_edge("add_note", END)
graph_builder.add_edge("list_notes", END)
graph_builder.add_edge("summarize_notes", END)
graph_builder.add_edge("search_notes", END)

# Compile the graph
graph = graph_builder.compile()

def main():
    # Initialize state
    state = {"messages": [], "notes": []}
    
    print("Welcome! You can chat, add notes, list notes, summarize notes, or search notes.")
    print("Commands:")
    print("- 'Add note: <your note>' to add a note")
    print("- 'Show my notes' to list all notes")
    print("- 'Summarize my notes' to get a summary")
    print("- 'Find notes about <topic>' to search notes")
    print("- Type anything else to chat")
    print("- Type 'quit' to exit.\n")

    while True:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        # Add user message to state
        state["messages"].append(HumanMessage(content=user_input))

        try:
            # Run graph
            result = graph.invoke(state)
            
            # Update state with result
            state = result
            
            # Print assistant reply
            last_message = state["messages"][-1]
            print("Assistant:", last_message.content)
            
        except Exception as e:
            print(f"Error: {e}")
            # Remove the last message that caused the error
            state["messages"] = state["messages"][:-1]

if __name__ == "__main__":
    main()
