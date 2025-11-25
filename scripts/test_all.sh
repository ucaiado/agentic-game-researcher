#!/bin/bash
# Test all UdaPlay tools and save outputs to docs/output/

set -e

OUTPUT_DIR="/app/docs/output"

echo "Running all tool tests..."
echo "Output directory: ${OUTPUT_DIR}"
echo ""

# Test retrieve_game
echo "Testing retrieve_game..."
bash /app/scripts/test_retrieve_game.sh 2>&1 | tee "${OUTPUT_DIR}/test_retrieve_game_output.txt"
echo ""

# Test evaluate_retrieval
echo "Testing evaluate_retrieval..."
bash /app/scripts/test_evaluate_retrieval.sh 2>&1 | tee "${OUTPUT_DIR}/test_evaluate_retrieval_output.txt"
echo ""

# Test game_web_search
echo "Testing game_web_search..."
bash /app/scripts/test_game_web_search.sh 2>&1 | tee "${OUTPUT_DIR}/test_game_web_search_output.txt"
echo ""

echo "All tool tests completed. Outputs saved to ${OUTPUT_DIR}"
