"""UdaPlay AI Agent Tools.

This module implements the three core tools for the game research agent:
1. retrieve_game - Search internal ChromaDB vector database
2. evaluate_retrieval - LLM-as-judge to assess retrieval quality
3. game_web_search - Fallback web search using Tavily API

Author: ucaiado, udacity
"""

import json
import os
from datetime import datetime
from tavily import TavilyClient
from tooling import tool
from llm import LLM
from vector_db import VectorStoreManager
from config import get_openai_api_key, OpenAIConfs, TemperatureSetting


# Initialize clients
OPENAI_API_KEY = get_openai_api_key()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Vector database setup using abstractions
vector_manager = VectorStoreManager(
    openai_api_key=OPENAI_API_KEY,
    persist_directory="/app/docs/chromadb",
    embedding_model=OpenAIConfs.EMBEDDING_SMALL,
)
vector_store = vector_manager.get_or_create_store("udaplay_games")

# Tavily client
tavily_client = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None

# LLM for evaluation
evaluation_llm = LLM(
    model=OpenAIConfs.GPT_4O_MINI, temperature=TemperatureSetting.DETERMINISTIC
)


@tool
def retrieve_game(query: str, n_results: int = 5) -> dict:
    """
    Search the internal game database using semantic search.

    This tool queries the vector database (via VectorStore abstraction) to find
    games that match the user's question based on semantic similarity using
    OpenAI embeddings.

    Args:
        query: The search query about games
        n_results: Number of results to return (default: 5, max: 10)

    Returns:
        Dictionary containing:
        - games: List of game dictionaries with metadata
        - count: Number of games found
        - query: Original query
        - metadata: Execution metadata (timestamp, source)
    """
    # Limit n_results
    n_results = min(n_results, 10)

    # Query vector database using abstraction
    results = vector_store.query(query_texts=[query], n_results=n_results)

    # Format results
    games = []
    for metadata, document, distance in zip(
        results["metadatas"][0], results["documents"][0], results["distances"][0]
    ):
        similarity_score = 1 - distance  # Convert distance to similarity
        game_info = {
            "name": metadata.get("Name"),
            "platform": metadata.get("Platform"),
            "genre": metadata.get("Genre"),
            "publisher": metadata.get("Publisher"),
            "year": metadata.get("YearOfRelease"),
            "description": metadata.get("Description"),
            "similarity_score": round(similarity_score, 3),
            "document": document,
        }
        games.append(game_info)

    return {
        "games": games,
        "count": len(games),
        "query": query,
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "source": "chromadb_vector_store",
        },
    }


@tool
def evaluate_retrieval(question: str, retrieved_docs: str) -> dict:
    """
    Evaluate if retrieved documents are sufficient to answer the question.

    This tool uses an LLM as a judge to determine if the retrieved game
    information is relevant and sufficient to answer the user's question.

    Args:
        question: The original user question
        retrieved_docs: JSON string or text of retrieved documents

    Returns:
        Dictionary containing:
        - useful: Boolean indicating if docs can answer the question
        - confidence: Float between 0-1 indicating confidence
        - description: Text explanation of the evaluation
        - recommendation: Either "use_internal" or "web_search"
        - metadata: Execution metadata (timestamp, evaluator)
    """
    # Build evaluation prompt
    evaluation_prompt = f"""You are an expert evaluator assessing whether retrieved
game information can answer a user's question.

USER QUESTION:
{question}

RETRIEVED GAME INFORMATION:
{retrieved_docs}

Evaluate if the retrieved information is sufficient and relevant to answer the user's question.

Respond in JSON format with:
{{
    "useful": true/false,
    "confidence": 0.0-1.0,
    "description": "Brief explanation of your evaluation",
    "recommendation": "use_internal" or "web_search"
}}

Guidelines:
- useful=true if information directly answers the question
- confidence: How confident you are (0.0 = not confident, 1.0 = very confident)
- recommendation="use_internal" if useful, otherwise "web_search"
- Be strict: if information is partial or uncertain, mark as not useful
"""

    # Get LLM evaluation
    response = evaluation_llm.invoke(evaluation_prompt)

    # Parse JSON response
    try:
        # Extract JSON from response
        content = response.content.strip()
        # Remove markdown code blocks if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        evaluation = json.loads(content)

        # Validate and set defaults
        return {
            "useful": evaluation.get("useful", False),
            "confidence": float(evaluation.get("confidence", 0.0)),
            "description": evaluation.get("description", "Evaluation completed"),
            "recommendation": evaluation.get("recommendation", "web_search"),
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "evaluator": "llm_judge",
            },
        }
    except (json.JSONDecodeError, ValueError) as e:
        # Fallback if JSON parsing fails
        return {
            "useful": False,
            "confidence": 0.0,
            "description": f"Error parsing evaluation: {str(e)}",
            "recommendation": "web_search",
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "evaluator": "llm_judge",
                "error": True,
            },
        }


@tool
def game_web_search(query: str) -> dict:
    """
    Search the web for game information using Tavily API.

    This tool is used as a fallback when the internal database doesn't
    have sufficient information to answer the user's question.

    Args:
        query: Search query about games

    Returns:
        Dictionary containing:
        - answer: AI-generated answer from web results
        - sources: List of source URLs
        - query: Original query
        - metadata: Execution metadata (timestamp, source, search_depth)
    """
    if not tavily_client:
        return {
            "answer": "Web search is not available (Tavily API key not configured)",
            "sources": [],
            "query": query,
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "source": "tavily_api",
                "available": False,
            },
        }

    # Search web with Tavily
    try:
        response = tavily_client.search(
            query=query, search_depth="advanced", include_answer=True, max_results=5
        )

        # Extract answer and sources
        answer = response.get("answer") or "No answer provided by Tavily"
        sources = [result.get("url") for result in response.get("results", [])]

        return {
            "answer": answer,
            "sources": sources,
            "query": query,
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "source": "tavily_api",
                "search_depth": "advanced",
            },
        }
    except Exception as e:
        return {
            "answer": f"Web search failed: {str(e)}",
            "sources": [],
            "query": query,
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "source": "tavily_api",
                "error": True,
            },
        }
