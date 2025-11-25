"""
Test script for evaluate_retrieval tool.

This script demonstrates the LLM-as-judge capability of the evaluate_retrieval tool,
showing how it assesses whether retrieved documents can answer a question.

Author: ucaiado
"""

import sys
import json
from pathlib import Path

# Add src to path (required before local imports)
sys.path.append(str(Path(__file__).parent.parent / "src"))

# pylint: disable=wrong-import-position,wrong-import-order
# Local imports must come after sys.path modification
from tools import retrieve_game, evaluate_retrieval
from utils import print_in_box
# pylint: enable=wrong-import-position,wrong-import-order

# Print test description
TEST_DESCRIPTION = (
    "Tests the evaluate_retrieval tool which uses an LLM as a judge to "
    "determine if retrieved documents are sufficient to answer a question."
)
print_in_box(TEST_DESCRIPTION, "Test: evaluate_retrieval Tool")

# Test scenarios
test_cases = [
    {
        "question": "What racing games are in the database?",
        "explanation": "Should find relevant racing games - expect USEFUL"
    },
    {
        "question": "When was PlayStation 5 released?",
        "explanation": "Database has old games - expect NOT USEFUL (needs web search)"
    },
    {
        "question": "Which games were published by Nintendo?",
        "explanation": "Should find Nintendo games if present - depends on data"
    }
]

for i, test_case in enumerate(test_cases, 1):
    question = test_case["question"]
    explanation = test_case["explanation"]

    # Print question before execution
    print_in_box(f"Question: {question}\n\nExpected: {explanation}", f"Test {i} - Executing")

    # First, retrieve relevant games
    retrieval_result = retrieve_game(query=question, n_results=3)

    # Format retrieved docs for evaluation
    retrieved_docs = json.dumps(retrieval_result['games'], indent=2)

    # Evaluate the retrieval
    evaluation = evaluate_retrieval(
        question=question,
        retrieved_docs=retrieved_docs
    )

    # Format output
    output = f"Question: {question}\n\n"
    output += f"Retrieved {retrieval_result['count']} games:\n"
    for game in retrieval_result['games']:
        output += f"  - {game['name']} ({game['year']}) - Score: {game['similarity_score']}\n"

    output += f"\nEvaluation Results:\n"
    output += f"  Useful: {evaluation['useful']}\n"
    output += f"  Confidence: {evaluation['confidence']}\n"
    output += f"  Recommendation: {evaluation['recommendation']}\n"
    output += f"  Explanation: {evaluation['description']}\n\n"
    output += f"Expected: {explanation}"

    print_in_box(output, f"Test Case {i}")

# Summary
SUMMARY = (
    "evaluate_retrieval Tool Test Complete!\n\n"
    "The tool successfully:\n"
    "1. Uses LLM to judge retrieval quality\n"
    "2. Returns structured evaluation (useful, confidence, recommendation)\n"
    "3. Provides explanations for decisions\n"
    "4. Determines whether to use internal knowledge or web search\n\n"
    "This tool enables the agent to make intelligent decisions about\n"
    "when to use internal data vs. when to search the web."
)

print_in_box(SUMMARY, "Test Summary")
