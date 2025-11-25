#!/bin/bash
# Execute RAG setup notebook (Part 1: ChromaDB + data loading)

set -e

cd /app

# Sync .py to .ipynb
echo "Syncing Jupyter notebook..."
jupytext --sync notebooks/Udaplay_01_starter_project.py

# Execute notebook with papermill
echo "Executing notebook with papermill..."
time papermill \
    notebooks/Udaplay_01_starter_project.ipynb \
    docs/output/Udaplay_01_solution_project.ipynb \
    --no-progress-bar \
    --log-output
