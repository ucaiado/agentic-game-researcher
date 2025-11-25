# # [STARTER] Udaplay Project

# ## Part 02 - Agent
#
# In this part of the project, you'll use your VectorDB to be part of your Agent as a tool.
#
# You're building UdaPlay, an AI Research Agent for the video game industry. The agent will:
# 1. Answer questions using internal knowledge (RAG)
# 2. Search the web when needed
# 3. Maintain conversation state
# 4. Return structured outputs
# 5. Store useful information for future use

# ### Setup

# %load_ext autoreload
# %autoreload 2

import warnings
warnings.filterwarnings('ignore')

# +
# Only needed for Udacity workspace

import importlib.util
import sys

# Check if 'pysqlite3' is available before importing
if importlib.util.find_spec("pysqlite3") is not None:
    import pysqlite3
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

# +
# TODO: Import the necessary libs
# For example:
# import os

# from lib.agents import Agent
# from lib.llm import LLM
# from lib.messages import UserMessage, SystemMessage, ToolMessage, AIMessage
# from lib.tooling import tool

from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path.cwd().parent / "src"))

from config import get_openai_api_key, OpenAIConfs, TemperatureSetting
from utils import print_in_box
from llm import LLM
from tools import retrieve_game, evaluate_retrieval, game_web_search
from agent import Agent

# +
# TODO: Load environment variables
# load_dotenv()

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

OPENAI_API_KEY = get_openai_api_key()  # Uses /app/.env default

print_in_box(
    "Environment loaded successfully",
    "Setup Complete"
)
# -
# ### Tools

# Build at least 3 tools:
# - retrieve_game: To search the vector DB
# - evaluate_retrieval: To assess the retrieval performance
# - game_web_search: If no good, search the web
#

# #### Retrieve Game Tool

# +
# TODO: Create retrieve_game tool
# It should use chroma client and collection you created
# chroma_client = chromadb.PersistentClient(path="chromadb")
# collection = chroma_client.get_collection("udaplay")
# Tool Docstring:
#    Semantic search: Finds most results in the vector DB
#    args:
#    - query: a question about game industry.
#
#    You'll receive results as list. Each element contains:
#    - Platform: like Game Boy, Playstation 5, Xbox 360...)
#    - Name: Name of the Game
#    - YearOfRelease: Year when that game was released for that platform
#    - Description: Additional details about the game

# Tool already implemented in src/tools.py and imported above
# Display tool information
params_str = ", ".join([p["name"] for p in retrieve_game.parameters])
print_in_box(
    f"Name: {retrieve_game.name}\n"
    f"Parameters: {params_str}\n\n"
    f"{retrieve_game.description.split('Args:')[0].strip()}",
    "Tool 1: retrieve_game"
)

# Test retrieve_game
print_in_box("Testing retrieve_game with sample query", "Tool Test")

test_query = "racing games with realistic physics"
result = retrieve_game(query=test_query, n_results=3)

output = f"Query: {result['query']}\nGames found: {result['count']}\n\n"
for i, game in enumerate(result['games'], 1):
    output += f"{i}. {game['name']} ({game['year']}) - Score: {game['similarity_score']}\n"
    output += f"   Platform: {game['platform']} | Genre: {game['genre']}\n\n"
print_in_box(output, "retrieve_game Test Results")
# -

# #### Evaluate Retrieval Tool

# +
# TODO: Create evaluate_retrieval tool
# You might use an LLM as judge in this tool to evaluate the performance
# You need to prompt that LLM with something like:
# "Your task is to evaluate if the documents are enough to respond the query. "
# "Give a detailed explanation, so it's possible to take an action to accept it or not."
# Use EvaluationReport to parse the result
# Tool Docstring:
#    Based on the user's question and on the list of retrieved documents,
#    it will analyze the usability of the documents to respond to that question.
#    args:
#    - question: original question from user
#    - retrieved_docs: retrieved documents most similar to the user query in the Vector Database
#    The result includes:
#    - useful: whether the documents are useful to answer the question
#    - description: description about the evaluation result

# Tool already implemented in src/tools.py and imported above
params_str = ", ".join([p["name"] for p in evaluate_retrieval.parameters])
print_in_box(
    f"Name: {evaluate_retrieval.name}\n"
    f"Parameters: {params_str}\n\n"
    f"{evaluate_retrieval.description.split('Args:')[0].strip()}",
    "Tool 2: evaluate_retrieval"
)

# Test evaluate_retrieval
import json

print_in_box("Testing evaluate_retrieval with sample data", "Tool Test")

question = "What racing games are available?"
docs = json.dumps(result['games'], indent=2)  # Reuse from previous test
evaluation = evaluate_retrieval(question=question, retrieved_docs=docs)

output = f"Question: {question}\n\n"
output += f"Useful: {evaluation['useful']}\n"
output += f"Confidence: {evaluation['confidence']}\n"
output += f"Recommendation: {evaluation['recommendation']}\n"
output += f"Description: {evaluation['description']}"
print_in_box(output, "evaluate_retrieval Test Results")
# -

# #### Game Web Search Tool

# +
# TODO: Create game_web_search tool
# Please use Tavily client to search the web
# Tool Docstring:
#    Semantic search: Finds most results in the vector DB
#    args:
#    - question: a question about game industry.

# Tool already implemented in src/tools.py and imported above
params_str = ", ".join([p["name"] for p in game_web_search.parameters])
print_in_box(
    f"Name: {game_web_search.name}\n"
    f"Parameters: {params_str}\n\n"
    f"{game_web_search.description.split('Args:')[0].strip()}",
    "Tool 3: game_web_search"
)

# Test game_web_search
print_in_box("Testing game_web_search with current query", "Tool Test")

web_query = "What are the best games released in 2024?"
web_result = game_web_search(query=web_query)

output = f"Query: {web_result['query']}\n\n"
output += f"Answer: {web_result['answer']}\n\n"

if web_result['sources']:
    output += f"Sources ({len(web_result['sources'])}):\n"
    for j, source in enumerate(web_result['sources'], 1):
        output += f"  {j}. {source}\n"
else:
    output += "Sources: None\n"

print_in_box(output, "game_web_search Test Results")
# -

# ### Agent

# +
# TODO: Create your Agent abstraction using StateMachine
# Equip with an appropriate model
# Craft a good set of instructions
# Plug all Tools you developed

# Create Agent with instructions and tools
instructions = """You are UdaPlay, an AI research assistant specialized in video game industry knowledge.

Your role is to help users find information about video games using your available tools:

1. **retrieve_game**: Search your internal game database for relevant information
2. **evaluate_retrieval**: Assess if retrieved information answers the user's question
3. **game_web_search**: Search the web when internal knowledge is insufficient

**Workflow:**
- Start by searching your internal database with retrieve_game
- Evaluate the results with evaluate_retrieval to check if they answer the question
- If evaluation indicates low confidence or insufficient information, use game_web_search
- Provide clear, informative answers citing your sources

**Guidelines:**
- Be concise but informative
- Cite specific games, platforms, and years when available
- If information is uncertain, acknowledge limitations
- Always try internal search before web search
- Combine multiple sources for comprehensive answers
"""

agent = Agent(
    model_name=OpenAIConfs.GPT_4O_MINI,
    instructions=instructions,
    tools=[retrieve_game, evaluate_retrieval, game_web_search],
    temperature=TemperatureSetting.DEFAULT
)

# Display agent configuration using agent attributes
tools_info = ", ".join([tool.name for tool in agent.tools])
print_in_box(
    f"Model: {agent.model_name}\n"
    f"Temperature: {agent.temperature}\n"
    f"Tools: {len(agent.tools)} ({tools_info})\n"
    "Agent uses StateMachine with session management",
    "Agent Ready"
)

# +
# TODO: Invoke your agent
# - When Pokémon Gold and Silver was released?
# - Which one was the first 3D platformer Mario game?
# - Was Mortal Kombat X realeased for Playstation 5?

# Query 1: When Pokémon Gold and Silver was released?
query1 = "When was Pokémon Gold and Silver released?"
print_in_box(f"Query: {query1}", "Executing Query 1")

run1 = agent.invoke(query=query1, session_id="query1")

# Get final response
final_state1 = run1.get_final_state()
response1 = final_state1["messages"][-1].content
print_in_box(response1, "Answer 1")

# +
# Query 2: Which one was the first 3D platformer Mario game?
query2 = "Which one was the first 3D platformer Mario game?"
print_in_box(f"Query: {query2}", "Executing Query 2")

run2 = agent.invoke(query=query2, session_id="query2")

final_state2 = run2.get_final_state()
response2 = final_state2["messages"][-1].content
print_in_box(response2, "Answer 2")

# +
# Query 3: Was Mortal Kombat X released for Playstation 5?
query3 = "Was Mortal Kombat X released for Playstation 5?"
print_in_box(f"Query: {query3}", "Executing Query 3")

run3 = agent.invoke(query=query3, session_id="query3")

final_state3 = run3.get_final_state()
response3 = final_state3["messages"][-1].content
print_in_box(response3, "Answer 3")
# -

# ### Summary

print_in_box(
    "Agent Testing Complete!\n\n"
    "Queries executed:\n"
    "1. \"When was Pokémon Gold and Silver released?\"\n"
    "2. \"Which one was the first 3D platformer Mario game?\"\n"
    "3. \"Was Mortal Kombat X released for Playstation 5?\"",
    "Agent Testing Summary"
)

# ### (Optional) Advanced

# +
# TODO: Update your agent with long-term memory
# TODO: Convert the agent to be a state machine, with the tools being pre-defined nodes

# Import the advanced agent
from advanced_agent import AdvancedResearchAgent

# Create advanced agent with explicit workflow
advanced_agent = AdvancedResearchAgent(
    owner="demo_user",
    model_name=OpenAIConfs.GPT_4O_MINI,
    temperature=TemperatureSetting.CREATIVE
)

print_in_box(
    f"Owner: {advanced_agent.owner}\n"
    f"Model: {advanced_agent.model_name}\n"
    f"Temperature: {advanced_agent.temperature}\n\n"
    "Workflow Steps:\n"
    "1. recall_memory (search long-term memory)\n"
    "2. retrieve_game (search internal database)\n"
    "3. evaluate_retrieval (LLM judges sufficiency)\n"
    "4. [branch] synthesize OR web_search → synthesize\n"
    "5. save_memory (store Q&A for future)\n\n"
    "Each step is visible in execution logs!",
    "Advanced Agent Ready"
)

# First query - Agent will save this to long-term memory
query_adv1 = "When was Pokémon Gold and Silver released?"
print_in_box(f"Query: {query_adv1}", "Executing Advanced Query 1")

run_adv1 = advanced_agent.invoke(query=query_adv1, session_id="adv_session1")
answer_adv1 = advanced_agent.get_final_answer(run_adv1)
print_in_box(answer_adv1, "Advanced Answer 1")

# Second query - Agent should recall information from first query
query_adv2 = "What do you remember about Pokémon game releases?"
print_in_box(f"Query: {query_adv2}", "Executing Advanced Query 2")

run_adv2 = advanced_agent.invoke(query=query_adv2, session_id="adv_session2")
answer_adv2 = advanced_agent.get_final_answer(run_adv2)
print_in_box(answer_adv2, "Advanced Answer 2")

# Third query - Recent information requiring web search
query_adv3 = "What are the latest Pokémon games released in 2024?"
print_in_box(f"Query: {query_adv3}", "Executing Advanced Query 3")

run_adv3 = advanced_agent.invoke(query=query_adv3, session_id="adv_session3")
answer_adv3 = advanced_agent.get_final_answer(run_adv3)
print_in_box(answer_adv3, "Advanced Answer 3")

print_in_box(
    "Advanced Agent Testing Complete!\n\n"
    "Queries executed:\n"
    "1. \"When was Pokémon Gold and Silver released?\" (saved to memory)\n"
    "2. \"What do you remember about Pokémon game releases?\" (recalled memory)\n"
    "3. \"What are the latest Pokémon games released in 2024?\" (web search)\n\n",
    "Advanced Agent Summary"
)
# -


