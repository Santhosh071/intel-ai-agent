import sys
import uuid
from loguru import logger
from agent import graph

logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}",
    level="WARNING",
)
logger.add(
    "logs/agent.log",
    rotation="10 MB",
    retention="7 days",
    level="INFO",
)

session_id = str(uuid.uuid4())[:8]   # Unique session each run
config     = {"configurable": {"thread_id": session_id}}
print("\n" + "═"*55)
print("  🤖  INTEL AI AGENT  —  Personal Assistant")
print("═"*55)
print("  Tools  : Weather · NASA · Crypto · Time · Documents")
print("  Type   : 'exit' or 'quit' to stop")
print("  Tip    : Ask about your documents after running ingest.py")
print("═"*55 + "\n")

while True:
    try:
        user_input = input("You: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n\nGoodbye! 👋")
        break

    if not user_input:
        continue
    if user_input.lower() in ("exit", "quit", "bye"):
        print("\nGoodbye! 👋")
        break

    try:
        state = graph.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
        )
        response = state["messages"][-1].content
        print(f"\nIntel: {response}\n")
    except Exception as e:
        print(f"\n⚠ Error: {e}\n")
        logger.error(f"graph.invoke failed: {e}")