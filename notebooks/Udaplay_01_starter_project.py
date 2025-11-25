# # [STARTER] Udaplay Project

# ## Part 01 - Offline RAG
#
# In this part of the project, you'll build your VectorDB using Chroma.
#
# The data is inside folder `project/starter/games`. Each file will become a document in the collection you'll create.
# Example.:
# ```json
# {
#   "Name": "Gran Turismo",
#   "Platform": "PlayStation 1",
#   "Genre": "Racing",
#   "Publisher": "Sony Computer Entertainment",
#   "Description": "A realistic racing simulator featuring a wide array of cars and tracks, setting a new standard for the genre.",
#   "YearOfRelease": 1997
# }
# ```
#

# ### Setup

# %load_ext autoreload
# %autoreload 2

import warnings
warnings.filterwarnings('ignore')

# +
# Only needed for Udacity workspace

import importlib.util
import sys

# Check if 'pysqlite3' is available before importing
if importlib.util.find_spec("pysqlite3") is not None:
    import pysqlite3
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
# -

import os
import sys
import json
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path.cwd().parent / "src"))

import chromadb
from chromadb.utils import embedding_functions
from fastprogress import progress_bar
from utils import print_in_box

# +
# TODO: Create a .env file with the following variables
# OPENAI_API_KEY="YOUR_KEY"
# CHROMA_OPENAI_API_KEY="YOUR_KEY"
# TAVILY_API_KEY="YOUR_KEY"
# -

# Import configuration helper
from config import get_openai_api_key, OpenAIConfs

# TODO: Load environment variables
OPENAI_API_KEY = get_openai_api_key()

print_in_box(
    "Environment loaded\nOpenAI API key configured\nReady to setup ChromaDB",
    "Setup Complete"
)

# ### VectorDB Instance

# TODO: Instantiate your ChromaDB Client
# Choose any path you want
chroma_client = chromadb.PersistentClient(path="/app/docs/chromadb")

# ### Collection

# TODO: Pick one embedding function
# If picking something different than openai,
# make sure you use the same when loading it
embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
    api_key=OPENAI_API_KEY,
    model_name=OpenAIConfs.EMBEDDING_SMALL
)

# TODO: Create a collection
# Choose any name you want
collection = chroma_client.get_or_create_collection(
    name="udaplay_games",
    embedding_function=embedding_fn
)

print_in_box(
    f"Collection: '{collection.name}'\n"
    f"Current documents: {collection.count()}\n"
    f"Embedding model: {OpenAIConfs.EMBEDDING_SMALL}",
    "ChromaDB Collection Ready"
)

# ### Add documents

# +
# Make sure you have a directory "project/starter/games"
data_dir = Path("/app/docs/games")

# Get initial count
initial_count = collection.count()

# Get list of JSON files using pathlib
json_files = sorted(data_dir.glob("*.json"))

print_in_box(
    f"Found {len(json_files)} game files to process",
    "Starting Data Load"
)

for file_path in progress_bar(json_files, total=len(json_files)):
    with open(file_path, "r", encoding="utf-8") as f:
        game = json.load(f)

    # You can change what text you want to index
    content = f"[{game['Platform']}] {game['Name']} ({game['YearOfRelease']}) - {game['Description']}"

    # Use file name (like 001) as ID
    doc_id = file_path.stem

    collection.upsert(
        ids=[doc_id],
        documents=[content],
        metadatas=[game]
    )

# Calculate added vs existing
final_count = collection.count()
added_count = final_count - initial_count

print_in_box(
    f"Collection '{collection.name}': {final_count} total games\n"
    f"Added: {added_count} | Already existed: {initial_count}",
    "Database Population Complete"
)
# -

# ### Semantic Search Demonstration
#
# This section demonstrates that the vector database supports semantic search,
# finding games by meaning rather than just keyword matching.

# +
# Test queries demonstrating semantic search capabilities
test_queries = [
    {
        "query": "racing games with realistic physics",
        "n_results": 3,
        "explanation": "Semantic search finds racing games even without exact keyword matches"
    },
    {
        "query": "games with exploration and puzzle mechanics",
        "n_results": 3,
        "explanation": "Finds games based on gameplay mechanics and style"
    },
    {
        "query": "action games about supernatural combat",
        "n_results": 3,
        "explanation": "Understands context and theme, not just literal words"
    }
]

print_in_box(
    "Demonstrating semantic search capabilities of ChromaDB.\n"
    "These queries show that the vector database finds games by meaning,\n"
    "not just keyword matching.",
    "Semantic Search Testing"
)
# -

for i, test in enumerate(test_queries, 1):
    # Perform semantic search using VectorStore
    results = collection.query(
        query_texts=[test["query"]],
        n_results=test["n_results"]
    )

    # Format results
    output = f"Query: {test['query']}\n\n"
    output += f"Top {test['n_results']} Results:\n"
    output += "-" * 60 + "\n"

    for j, (doc, metadata, distance) in enumerate(
        zip(results['documents'][0], results['metadatas'][0], results['distances'][0]),
        1
    ):
        similarity_score = 1 - distance  # Convert distance to similarity
        output += f"\n{j}. {metadata['Name']} ({metadata['YearOfRelease']})\n"
        output += f"   Platform: {metadata['Platform']}\n"
        output += f"   Genre: {metadata['Genre']}\n"
        output += f"   Similarity: {similarity_score:.3f}\n"
        output += f"   Description: {metadata['Description'][:100]}...\n"

    output += "\n" + "-" * 60 + "\n"
    output += f"Why it works: {test['explanation']}"

    print_in_box(output, f"Query {i} Results")

# Summary of semantic search tests
print_in_box(
    "Semantic Search Demonstration Complete!\n\n"
    "Tests executed:\n"
    "1. \"racing games with realistic physics\" - 3 results\n"
    "2. \"games with exploration and puzzle mechanics\" - 3 results\n"
    "3. \"action games about supernatural combat\" - 3 results",
    "Semantic Search Summary"
)


