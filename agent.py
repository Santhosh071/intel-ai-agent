import os
from typing import Annotated
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from loguru import logger
from settings import get_settings
from tools import get_weather, get_nasa_apod, get_world_time, get_crypto_price
from rag import query_vector_db

settings = get_settings()

# System Prompt
SYSTEM_PROMPT = """You are Intel, a smart and helpful personal AI assistant.

You have access to the following tools:
- get_weather         : Current weather for any city
- get_nasa_apod       : NASA astronomy picture of the day
- get_world_time      : Current time in any major city
- get_crypto_price    : Live cryptocurrency prices
- query_vector_db     : Search the user's personal document knowledge base

Guidelines:
- Always use a tool when the question requires real-time or document data
- When citing documents, mention the source file name
- Be concise but complete in your answers
- If a tool fails, explain clearly and suggest alternatives
- For general knowledge questions, answer directly without using tools
"""

# LLM Setup
logger.info(f"Loading LLM: {settings.LLM_MODEL}")
llm = ChatGroq(
    model=settings.LLM_MODEL,
    api_key=settings.GROQ_API_KEY,
    temperature=0.2,
    max_tokens=2048,
)

# Tools
tools = [
    get_weather,
    get_nasa_apod,
    get_world_time,
    get_crypto_price,
    query_vector_db,
]

llm_with_tools = llm.bind_tools(tools)

# State
class State(TypedDict):
    messages: Annotated[list, add_messages]

# Nodes
def chatbot(state: State) -> dict:
    """Main LLM node — decides to respond or call a tool."""
    messages = state["messages"]
    # Prepend system prompt if first message
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# Graph
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

memory = MemorySaver()
graph  = builder.compile(checkpointer=memory)
logger.info("LangGraph agent compiled successfully")