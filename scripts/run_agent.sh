#!/bin/bash
# Execute agent notebook (Part 2: Tools + stateful agent)

set -e

cd /app

# Sync .py to .ipynb
echo "Syncing Jupyter notebook..."
jupytext --sync notebooks/Udaplay_02_starter_project.py

# Execute notebook with papermill
echo "Executing notebook with papermill..."
time papermill \
    notebooks/Udaplay_02_starter_project.ipynb \
    docs/output/Udaplay_02_solution_project.ipynb \
    --no-progress-bar \
    --log-output
