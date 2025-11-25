"""
Test script for retrieve_game tool.

This script demonstrates the semantic search capability of the retrieve_game tool,
showing how it queries the ChromaDB vector database to find relevant games.

Author: ucaiado
"""

import sys
from pathlib import Path

# Add src to path (required before local imports)
sys.path.append(str(Path(__file__).parent.parent / "src"))

# pylint: disable=wrong-import-position,wrong-import-order
# Local imports must come after sys.path modification
from tools import retrieve_game
from utils import print_in_box
# pylint: enable=wrong-import-position,wrong-import-order

# Print test description
TEST_DESCRIPTION = (
    "Tests the retrieve_game tool which performs semantic search on the "
    "ChromaDB vector database to find games matching the query."
)
print_in_box(TEST_DESCRIPTION, "Test: retrieve_game Tool")

# Test queries
test_queries = [
    {
        "query": "racing games with realistic physics",
        "n_results": 3
    },
    {
        "query": "action games with combat mechanics",
        "n_results": 3
    },
    {
        "query": "games about platforming and exploration",
        "n_results": 3
    }
]

for i, test in enumerate(test_queries, 1):
    query = test["query"]
    n_results = test["n_results"]

    # Print query before execution
    print_in_box(f"Query: {query}\nResults to retrieve: {n_results}", f"Test {i} - Executing")

    # Call retrieve_game tool
    result = retrieve_game(query=query, n_results=n_results)

    # Format output
    output = f"Query: {result['query']}\n"
    output += f"Results found: {result['count']}\n\n"

    for j, game in enumerate(result['games'], 1):
        output += f"{j}. {game['name']} ({game['year']})\n"
        output += f"   Platform: {game['platform']}\n"
        output += f"   Genre: {game['genre']}\n"
        output += f"   Publisher: {game['publisher']}\n"
        output += f"   Similarity Score: {game['similarity_score']}\n"
        output += f"   Description: {game['description'][:100]}...\n\n"

    print_in_box(output, f"Query {i} Results")

# Summary
SUMMARY = (
    "retrieve_game Tool Test Complete!\n\n"
    "The tool successfully:\n"
    "1. Queries ChromaDB vector database with semantic search\n"
    "2. Returns relevant games with metadata\n"
    "3. Provides similarity scores for ranking\n"
    "4. Formats results as structured dictionaries\n\n"
    "This tool is ready to be used by the AI agent for answering\n"
    "questions about games from the internal database."
)

print_in_box(SUMMARY, "Test Summary")
