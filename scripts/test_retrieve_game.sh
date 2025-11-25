#!/bin/bash
# Test script for retrieve_game tool

set -e

cd /app/tests
time python test_retrieve_game.py
