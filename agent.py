from typing import Annotated
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from loguru import logger
from settings import get_settings
from tools import (
    get_weather,
    get_nasa_apod,
    get_world_time,
    get_crypto_price,
    web_search,
    get_news,
)
from rag import query_vector_db

settings = get_settings()

SYSTEM_PROMPT = """You are Intel, a smart and helpful personal AI assistant.

You have access to the following tools:
- get_weather      : Current weather for any city in the world
- get_nasa_apod    : NASA astronomy picture of the day
- get_world_time   : Current time in any city in the world
- get_crypto_price : Live cryptocurrency prices in USD and INR
- web_search       : Search the live internet for current information
- get_news         : Get latest news articles on any topic
- query_vector_db  : Search the user's personal document knowledge base

STRICT RULES — follow these without exception:
- If the user asks for the current time or what time it is ANYWHERE — always call get_world_time. Never answer time questions from your own knowledge.
- If the user asks for weather ANYWHERE — always call get_weather. Never answer weather from your own knowledge.
- If the user asks for any price or crypto — always call get_crypto_price. Never answer prices from your own knowledge.
- If the user asks about news, current events, or what is happening — always call get_news or web_search.
- If the user asks about their documents, files, or notes — always call query_vector_db.
- Only answer directly from your own knowledge for general topics like history, science, math, or explanations.

When citing documents always mention the source file and page number.
Be concise but complete in your answers.

Guidelines:
- Always use a tool when the question requires real-time or document data
- Use web_search for anything recent, current, or not in documents
- Use get_news for current events, sports, politics, technology news
- When citing documents always mention the source file and page number
- Be concise but complete in your answers
- If a tool fails explain clearly and suggest alternatives
- For general knowledge answer directly without tools
"""

def get_memory():
    """PostgreSQL if available, else MemorySaver."""
    if settings.DATABASE_URL:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            import psycopg

            conn = psycopg.connect(
                settings.DATABASE_URL,
                autocommit       = True,
                prepare_threshold = None,
            )
            memory = PostgresSaver(conn)
            memory.setup()
            logger.info("✓ Memory: PostgreSQL (Supabase) — persistent across restarts")
            return memory
        except Exception as e:
            logger.warning(f"PostgreSQL memory failed: {e} — falling back to MemorySaver")

    from langgraph.checkpoint.memory import MemorySaver
    logger.info("✓ Memory: MemorySaver (in-RAM) — resets on restart")
    return MemorySaver()

logger.info(f"Loading LLM: {settings.LLM_MODEL}")
llm = ChatGroq(
    model        = settings.LLM_MODEL,
    api_key      = settings.GROQ_API_KEY,
    temperature  = 0.2,
    max_tokens   = 2048,
)

tools = [
    get_weather,
    get_nasa_apod,
    get_world_time,
    get_crypto_price,
    web_search,
    get_news,
    query_vector_db,
]

llm_with_tools = llm.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State) -> dict:
    """Main LLM node — decides to respond or call a tool."""
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

memory  = get_memory()
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
graph = builder.compile(checkpointer=memory)

logger.info("✓ LangGraph agent compiled successfully")