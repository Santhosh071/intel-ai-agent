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
    get_metal_price,
    get_stock_price,
    get_indian_markets,
    get_fuel_prices,
    get_cricket_info,
)
from rag import query_vector_db

settings = get_settings()

SYSTEM_PROMPT = """You are Intel, an AI assistant for Indian users.

TOOLS AVAILABLE:
get_weather, get_nasa_apod, get_world_time, get_crypto_price,
web_search, get_news, get_metal_price, get_stock_price,
get_indian_markets, get_fuel_prices, get_cricket_info, query_vector_db

STRICT RULES:
- Time → get_world_time
- Weather → get_weather
- Crypto → get_crypto_price
- Gold/Silver/Metal → get_metal_price
- Stocks → get_stock_price
- Sensex/Nifty → get_indian_markets
- Petrol/Diesel → get_fuel_prices
- Cricket/IPL → get_cricket_info
- News → get_news or web_search
- Documents → query_vector_db
- Call ONLY ONE tool per question. Never call multiple tools together.

CURRENCY: Always show INR (₹) first, USD second.
Use Indian format: Lakhs, Crores.

LANGUAGE: Reply in the same language the user writes in.
Tamil → Tamil, Hindi → Hindi, English → English.

Cite source file and page when using documents.
"""

def get_memory():
    if settings.DATABASE_URL:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            import psycopg
            conn = psycopg.connect(
                settings.DATABASE_URL,
                autocommit        = True,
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
    model               = settings.LLM_MODEL,
    api_key             = settings.GROQ_API_KEY,
    temperature         = 0.2,
    max_tokens          = 1024,
    parallel_tool_calls = False,
)

tools = [
    get_weather,
    get_nasa_apod,
    get_world_time,
    get_crypto_price,
    web_search,
    get_news,
    get_metal_price,
    get_stock_price,
    get_indian_markets,
    get_fuel_prices,
    get_cricket_info,
    query_vector_db,
]

llm_with_tools = llm.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State) -> dict:
    messages = state["messages"]
    if len(messages) > 6:
        messages = messages[-6:]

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