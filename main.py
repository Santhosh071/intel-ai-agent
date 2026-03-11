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

session_id = "gunat-main-session"
config     = {"configurable": {"thread_id": session_id}}

print("\n" + "═"*55)
print("  🤖  INTEL AI AGENT  —  Personal Assistant")
print("═"*55)
print("  Tools  : Weather · NASA · Crypto · Time · Documents")
print("  Tools  : Web Search · News")
print("  Type   : 'exit' or 'quit' to stop")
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
        print("\nIntel: ", end="", flush=True)

        final_response = ""

        for chunk in graph.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config  = config,
            stream_mode = "values",
        ):
            messages = chunk.get("messages", [])
            if messages:
                last = messages[-1]
                if hasattr(last, "content") and last.content:
                    if not hasattr(last, "tool_calls") or not last.tool_calls:
                        if last.content != final_response:
                            new_text = last.content[len(final_response):]
                            print(new_text, end="", flush=True)
                            final_response = last.content

        print("\n")

    except Exception as e:
        print(f"\n\n⚠ Error: {e}\n")
        logger.error(f"Streaming failed: {e}")