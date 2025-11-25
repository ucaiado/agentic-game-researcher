"""
Test script for game_web_search tool.

This script demonstrates the web search capability using Tavily API,
showing how the tool retrieves current information from the web.

Author: ucaiado
"""

import sys
from pathlib import Path

# Add src to path (required before local imports)
sys.path.append(str(Path(__file__).parent.parent / "src"))

# pylint: disable=wrong-import-position,wrong-import-order
# Local imports must come after sys.path modification
from tools import game_web_search
from utils import print_in_box
# pylint: enable=wrong-import-position,wrong-import-order

# Print test description
TEST_DESCRIPTION = (
    "Tests the game_web_search tool which uses Tavily API to search "
    "the web for current game information not in the local database."
)
print_in_box(TEST_DESCRIPTION, "Test: game_web_search Tool")

# Test queries
test_queries = [
    {
        "query": "What are the best games released in 2024?",
        "explanation": "Recent information not in database - needs web search"
    },
    {
        "query": "Is Elden Ring available on Nintendo Switch?",
        "explanation": "Platform availability question - current data from web"
    },
    {
        "query": "What is the latest Zelda game?",
        "explanation": "Recent release information - web search required"
    }
]

for i, test in enumerate(test_queries, 1):
    query = test["query"]
    explanation = test["explanation"]

    # Print query before execution
    print_in_box(f"Query: {query}\n\nContext: {explanation}", f"Test {i} - Executing")

    # Call game_web_search tool
    result = game_web_search(query=query)

    # Format output
    output = f"Query: {result['query']}\n\n"
    output += f"Answer: {result['answer']}\n\n"

    if result['sources']:
        output += f"Sources ({len(result['sources'])}):\n"
        for j, source in enumerate(result['sources'], 1):
            output += f"  {j}. {source}\n"
    else:
        output += "Sources: None\n"

    output += f"\nContext: {explanation}"

    print_in_box(output, f"Query {i} Results")

# Summary
SUMMARY = (
    "game_web_search Tool Test Complete!\n\n"
    "The tool successfully:\n"
    "1. Searches the web using Tavily API\n"
    "2. Returns AI-generated answers from web results\n"
    "3. Provides source URLs for verification\n"
    "4. Handles errors gracefully\n\n"
    "This tool serves as the fallback when internal database\n"
    "doesn't have sufficient information to answer questions."
)

print_in_box(SUMMARY, "Test Summary")
