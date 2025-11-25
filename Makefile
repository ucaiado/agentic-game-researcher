SHELL := /bin/bash
DEFAULT_GOAL := help
LINT_FILE ?= src/tools.py

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

# Docker Management
docker-build:  ## Build the Docker image
	docker-compose build

bash:  ## Open an interactive terminal in Docker container
	docker-compose run --rm udaplay bash

jupyter:  ## Start Jupyter notebook server (access at http://localhost:8888)
	docker-compose --profile jupyter up jupyter

# Code Quality
lint-files:  ## Run ruff and pylint on specified file (PARAMETER: LINT_FILE)
	docker-compose run --rm udaplay bash -c "ruff format $(LINT_FILE) && ruff check $(LINT_FILE) --fix && pylint $(LINT_FILE)"

# UdaPlay Tests
test-retrieve:  ## Test retrieve_game tool
	docker-compose run --rm udaplay bash scripts/test_retrieve_game.sh

test-evaluate:  ## Test evaluate_retrieval tool
	docker-compose run --rm udaplay bash scripts/test_evaluate_retrieval.sh

test-web-search:  ## Test game_web_search tool
	docker-compose run --rm udaplay bash scripts/test_game_web_search.sh

test-all:  ## Run all tests and save outputs to docs/output/
	docker-compose run --rm udaplay bash scripts/test_all.sh

# Notebook Execution
run-rag-setup:  ## Execute RAG setup notebook (Part 1: ChromaDB + data loading)
	docker-compose run --rm udaplay bash scripts/run_rag_setup.sh

run-agent:  ## Execute agent notebook (Part 2: Tools + stateful agent)
	docker-compose run --rm udaplay bash scripts/run_agent.sh
