from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.messages import HumanMessage
# tools
from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient
# database playlist tool
from langchain_community.utilities import SQLDatabase

# memory
from langgraph.checkpoint.memory import InMemorySaver

#mcp client
from langchain_mcp_adapters.client import MultiServerMCPClient

#agent state
from langchain.agents import AgentState

load_dotenv()


# system_prompt = """
# You are a highly experienced chef.

# You create recipes based on ingredients provided by the user.

# If you need additional cooking information, nutritional data,
# or recipe inspiration, use the web_search tool.
# """

# initialize the MCP client and get tools
client = MultiServerMCPClient(
    {
        "travel_server": {
                "transport": "streamable_http",
                "url": "https://mcp.kiwi.com"
            }
    },
)

tools = await client.get_tools()

#websearch tool
tavily_client = TavilyClient()
@tool
def web_search(query: str) -> Dict[str, Any]:
    """Search the web for information"""

    return tavily_client.search(query)


# database tool to search for playlist
db = SQLDatabase.from_uri("sqlite:///resources/Chinook.db")
@tool
def query_playlist_db(query: str) -> str:

    """Query the database for playlist information"""

    try:
        return db.run(query)
    except Exception as e:
        return f"Error querying database: {e}"


# define agent state for wedding planning
class WeddingState(AgentState):
    origin: str
    destination: str
    guest_count: str
    genre: str

# model
model = init_chat_model(
    model="gpt-4.1-mini",
    max_tokens=1000,
    temperature=0.5
)

# memory saver
memory = InMemorySaver()

# agents

# database agent (playlists)
playlist_agent = create_agent(
    model=model,
    system_prompt=system_prompt,
    tools=tools,
    checkpointer=memory,
)

#websearch agent (venues)
venue_agent = create_agent(
    model=model,
    system_prompt=system_prompt,
    tools=[web_search],
    checkpointer=memory,
)

# database agent (playlists)
playlist_agent = create_agent(
    model=model,
    system_prompt=system_prompt,
    tools=[query_playlist_db],
    checkpointer=memory,
)


# for retaining memory
thread_id = "user_1"

# infinite loop for chat
while True:
    user_input = input("You: ")

    # for exiting the chat
    if user_input.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye!")
        break

    # skip empty input
    if not user_input.strip():
        continue

    # invoke the agent
    response = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config={"configurable": {"thread_id": thread_id}}
    )

    # find last non-empty response
    for message in reversed(response["messages"]):
        if hasattr(message, "content") and message.content:
            print("Bot:", message.content)
            break
