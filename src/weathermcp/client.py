from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.graph import StateGraph, START, END
import asyncio
import logging
import os
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import shlex

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# MCP server launch config
server_params = StdioServerParameters(
    command="python",
    args=["-m", "weathermcp.server"]
)

# LangGraph state definition


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


async def create_graph(session):
    # Load tools from MCP server
    tools = await load_mcp_tools(session)

    # Get Google API key
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is not set")

    # LLM configuration
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", temperature=0, google_api_key=google_api_key)
    llm_with_tools = llm.bind_tools(tools)

    # Prompt template with user/assistant chat only
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that uses tools to get the current weather for a location."),
        MessagesPlaceholder("messages")
    ])

    chat_llm = prompt_template | llm_with_tools

    # Define chat node
    def chat_node(state: State) -> State:
        response = chat_llm.invoke({"messages": state["messages"]})
        return {"messages": [response]}

    # Build LangGraph with tool routing
    graph = StateGraph(State)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tool_node", ToolNode(tools=tools))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition, {
        "tools": "tool_node",
        "__end__": END
    })
    graph.add_edge("tool_node", "chat_node")

    return graph.compile(checkpointer=MemorySaver())


def list_prompts(prompts):
    """
    Prints the cached list of available prompts in a user-friendly format.
    """
    if not prompts:
        print("\nNo prompts were found on the server.")
        return

    print("\nAvailable Prompts and Their Arguments:")
    print("---------------------------------------")
    for p in prompts:
        print(f"Prompt: {p.name}")
        if p.arguments:
            arg_list = [f"<{arg.name}>" for arg in p.arguments]
            print(f"  Arguments: {' '.join(arg_list)}")
        else:
            print("  Arguments: None")

    print("\nUsage: /prompt <prompt_name> \"arg1\" \"arg2\" ...")
    print("---------------------------------------")


async def handle_prompt(session, command: str, prompts) -> str | None:
    """
    Parses a user command to invoke a specific prompt from the server,
    then returns the generated prompt text. Validates against cached prompt
    definitions to avoid redundant server calls.
    """
    try:
        parts = shlex.split(command.strip())
        if len(parts) < 2:
            print("\nUsage: /prompt <prompt_name> \"arg1\" \"arg2\" ...")
            return None

        prompt_name = parts[1]
        user_args = parts[2:]

        if not prompts:
            print("\nError: No prompts available on the server.")
            return None

        # Find the specific prompt definition the user is asking for
        prompt_def = next(
            (p for p in prompts if p.name == prompt_name), None)

        if not prompt_def:
            print(f"\nError: Prompt '{prompt_name}' not found on the server.")
            return None

        # Check if the number of user-provided arguments matches what the prompt expects
        expected_args = prompt_def.arguments or []
        if len(user_args) != len(expected_args):
            arg_names = [arg.name for arg in expected_args]
            print(
                f"\nError: Invalid number of arguments for prompt '{prompt_name}'.")
            print(
                f"Expected {len(expected_args)} arguments: {', '.join(arg_names)}")
            return None

        # Build the argument dictionary
        arg_dict = {arg.name: val for arg, val in zip(
            expected_args, user_args)}

        # Fetch the prompt from the server using the validated name and arguments
        prompt_response = await session.get_prompt(prompt_name, arg_dict)

        # Extract the text content from the response
        if not prompt_response.messages:
            print("\nError: Server returned an empty prompt response.")
            return None
        prompt_text = prompt_response.messages[0].content.text

        print("\n--- Prompt loaded successfully. Preparing to execute... ---")
        # Return the fetched text to be used by the agent
        return prompt_text

    except Exception as e:
        print(f"\nAn error occurred during prompt invocation: {e}")
        return None


async def list_resources(session):
    """
    Fetches the list of available resources from the connected server
    and prints them in a user-friendly format.
    """
    try:
        resource_response = await session.list_resources()

        if not resource_response or not resource_response.resources:
            print("\nNo resources found on the server.")
            return

        print("\nAvailable Resources:")
        print("--------------------")
        for r in resource_response.resources:
            # The URI is the unique identifier for the resource
            print(f"  Resource URI: {r.uri}")
            # The description comes from the resource function's docstring
            if r.description:
                print(f"    Description: {r.description.strip()}")

        print("\nUsage: /resource <resource_uri>")
        print("--------------------")

    except Exception as e:
        print(f"Error fetching resources: {e}")


async def handle_resource(session, command: str) -> str | None:
    """
    Parses a user command to fetch a specific resource from the server
    and returns its content as a single string.
    """
    try:
        # The command format is "/resource <resource_uri>"
        parts = shlex.split(command.strip())
        if len(parts) != 2:
            print("\nUsage: /resource <resource_uri>")
            return None

        resource_uri = parts[1]

        print(f"\n--- Fetching resource '{resource_uri}'... ---")

        # Use the session's `read_resource` method with the provided URI
        response = await session.read_resource(resource_uri)

        if not response or not response.contents:
            print("Error: Resource not found or content is empty.")
            return None

        # Extract text from all TextContent objects and join them
        # This handles cases where a resource might be split into multiple parts
        text_parts = [
            content.text for content in response.contents if hasattr(content, "text")
        ]

        if not text_parts:
            print("Error: Resource content is not in a readable text format.")
            return None

        resource_content = "\n".join(text_parts)

        print("--- Resource loaded successfully. ---")
        return resource_content

    except Exception as e:
        print(f"\nAn error occurred while fetching the resource: {e}")
        return None


async def _main():
    """Async entry point for the weather MCP client."""
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            agent = await create_graph(session)

            # Cache prompt definitions to avoid redundant server calls
            prompt_response = await session.list_prompts()
            prompts = prompt_response.prompts if prompt_response else []

            logger.info("Weather MCP agent is ready.")
            print("\nWeather MCP agent is ready. Type 'exit', 'quit', or 'q' to quit.")
            print("Type a question, or use one of the following commands:")
            print("  /prompts                           - to list available prompts")
            print("  /prompt <prompt_name> \"args\"...  - to run a specific prompt")

            try:
                while True:
                    # Store the final message to be sent to the agent
                    message_to_agent = ""

                    user_input = input("\nYou: ").strip()

                    # Skip empty input
                    if not user_input:
                        continue

                    # Check for exit commands
                    if user_input.lower() in {"exit", "quit", "q"}:
                        print("Goodbye!")
                        break

                    # --- Command Handling Logic ---
                    if user_input.lower() == "/prompts":
                        list_prompts(prompts)
                        continue  # Command is done, loop back for next input

                    elif user_input.startswith("/prompt"):
                        # The handle_prompt function now returns the prompt text or None
                        prompt_text = await handle_prompt(session, user_input, prompts)
                        if prompt_text:
                            message_to_agent = prompt_text
                        else:
                            # If prompt fetching failed, loop back for next input
                            continue
                    elif user_input.lower() == "/resources":
                        await list_resources(session)
                        continue
                    elif user_input.startswith("/resource"):
                        # Fetch the resource content using our new function
                        resource_content = await handle_resource(session, user_input)

                        if resource_content:
                            # Ask the user what action to take on the loaded content
                            action_prompt = input("Resource loaded. What should I do with this content? (Press Enter to just save to context)\n> ").strip()
                            
                            # If user provides an action, combine it with the resource content
                            if action_prompt:
                                message_to_agent = f"""
                                CONTEXT from a loaded resource:
                                ---
                                {resource_content}
                                ---
                                TASK: {action_prompt}
                                """
                            # If user provides no action, create a default message to save the context
                            else:
                                print("No action specified. Adding resource content to conversation memory...")
                                message_to_agent = f"""
                                Please remember the following context for our conversation. Just acknowledge that you have received it.
                                ---
                                CONTEXT:
                                {resource_content}
                                ---
                                """                    
                    else:
                        # For a normal chat message, the message is just the user's input
                        message_to_agent = user_input

                    # Final agent invocation
                    # All paths (regular chat or successful prompt) now lead to this single block
                    if message_to_agent:
                        try:
                            # LangGraph expects a list of messages
                            response = await agent.ainvoke(
                                {"messages": [("user", message_to_agent)]},
                                config={"configurable": {
                                    "thread_id": "weather-session"}}
                            )
                            last_message = response["messages"][-1]
                            content = last_message.content
                            if isinstance(content, list):
                                text = "".join(
                                    block["text"] for block in content
                                    if isinstance(block, dict) and block.get("type") == "text"
                                )
                            else:
                                text = content
                            print("AI:", text)
                        except Exception as e:
                            print("Error:", e)
            except KeyboardInterrupt:
                print("\nGoodbye!")


def main():
    """Synchronous entry point for the console script."""
    asyncio.run(_main())


if __name__ == "__main__":
    main()
