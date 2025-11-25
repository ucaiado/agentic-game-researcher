#!/bin/bash
# Test script for game_web_search tool

set -e

cd /app/tests
time python test_game_web_search.py
