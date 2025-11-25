#!/bin/bash
# Test script for evaluate_retrieval tool

set -e

cd /app/tests
time python test_evaluate_retrieval.py
