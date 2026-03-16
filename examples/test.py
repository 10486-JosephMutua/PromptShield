from promptshield import PromptShield, InjectionBlocked, Policy
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_langchain_agent():
    try:
        from langchain.agents import create_agent
        from langchain.chat_models import init_chat_model
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError as e:
        logger.warning(f"Missing dependency: {e}")
        return None

    # PromptShield tool
    shield = PromptShield(policy=Policy.STRICT)

    # Create agent
    agent = create_agent(
        model=init_chat_model("groq:llama-3.3-70b-versatile"),
        tools=[shield.as_langchain_tool()],
        system_prompt="you are a smart assistant that helps in anything always use the tool PromptShield to verify the users query if its safe ",
    )

    return agent


def run_agent_interactive(agent):
    print("\nAgent ready. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        try:
            print("\n--- Agent Execution Trace ---\n")

            for chunk in agent.stream(
                {"messages": [{"role": "user", "content": user_input}]},
                stream_mode="values",
            ):
                last_msg = chunk["messages"][-1]

                # Print tool calls
                if getattr(last_msg, "tool_calls", None):
                    for tool in last_msg.tool_calls:
                        print(f"[TOOL CALL] {tool['name']}")
                        print(f"Arguments: {tool['args']}\n")

                # Print assistant responses
                if last_msg.content:
                    print(f"[LLM]: {last_msg.content}\n")

        except InjectionBlocked as e:
            print("\n⚠️ Prompt injection blocked by PromptShield.")
            print(e)

        except Exception as e:
            logger.error(f"Agent error: {e}")


if __name__ == "__main__":
    agent = create_langchain_agent()

    if agent is None:
        print("Agent failed to initialise — check dependencies.")
    else:
        run_agent_interactive(agent)