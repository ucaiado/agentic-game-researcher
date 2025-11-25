AI Game Research Agent
==============================

This project is part of the [Agentic AI Nanodegree](https://www.udacity.com/course/agentic-ai--nd900)
 program from Udacity. I develop an intelligent AI research agent for the video
 game industry that combines local knowledge retrieval (RAG with ChromaDB) and
 web search capabilities (Tavily API) to answer questions about video games.
 The solution consists of two main components: (1) an offline RAG system that
 indexes game information in a vector database for semantic search, and (2) an
 agentic workflow that intelligently decides when to use internal knowledge
 versus web search, with advanced features including long-term memory and
 structured outputs.


### Install
To set up your environment to run the code in this repository:

**1. Configure API Keys:**

Copy the `.env.example` file to `.env` and fill in your API keys:

```shell
cp .env.example .env
```

Then edit the `.env` file with your actual API keys:
- `OPENAI_API_KEY` - Get from https://platform.openai.com/api-keys
- `CHROMA_OPENAI_API_KEY` - Can be the same as OPENAI_API_KEY
- `TAVILY_API_KEY` - Get from https://tavily.com

**2. Build Docker Image:**

Install Docker and Make in your machine, then build the Docker image:

```shell
$ make docker-build
```


### Run
In a terminal or command window, navigate to the project root directory (that contains
this README) and run the following commands. Outputs from `run-rag-setup`, `run-agent`
and `test-all` are saved to `docs/output/`.

**Setup Vector Database (Part 1):**
```shell
$ make run-rag-setup  # Populate ChromaDB and run semantic search demo
```

**Run Agent Queries (Part 2):**
```shell
$ make run-agent      # Execute agent with test queries
```

**Run Tests:**
```shell
$ make test-all                  # Run all tool tests
$ make test-retrieve             # Test retrieve_game only
$ make test-evaluate             # Test evaluate_retrieval only
$ make test-web-search           # Test game_web_search only
$ make lint-files LINT_FILE=src/tools.py  # Run code quality checks
```

**Interactive Development:**

For interactive development and experimentation, start Jupyter Lab:
```shell
$ make jupyter         # Access at http://localhost:8888
```

This allows you to run the notebooks interactively, modify code, and test
different queries in a browser-based environment.


### Project Structure
```
.
├── src/                        # Python source code (flat structure)
│   ├── config.py               # Configuration & API keys
│   ├── utils.py                # Utility functions (print_in_box)
│   ├── messages.py             # Message abstractions
│   ├── llm.py                  # LLM wrapper
│   ├── state_machine.py        # Workflow orchestration
│   ├── tooling.py              # Tool decorator & schema generation
│   ├── vector_db.py            # ChromaDB wrapper
│   ├── documents.py            # Document abstractions
│   ├── memory.py               # Long-term memory with vector storage
│   ├── tools.py                # 3 UdaPlay tools (retrieve, evaluate, web_search)
│   ├── agent.py                # Basic Agent with internal StateMachine
│   └── advanced_agent.py       # Advanced Agent with explicit StateMachine & LTM
├── notebooks/
│   ├── Udaplay_01_starter_project.ipynb  # Part 1: RAG setup
│   └── Udaplay_02_starter_project.ipynb  # Part 2: Agent queries & advanced features
├── docs/
│   ├── games/                  # 15 game JSON files
│   ├── chromadb/               # Persistent vector database
│   └── output/                 # Saved tests and notebooks outputs
├── tests/                      # Unit tests for tools
├── scripts/                    # Bash automation scripts
├── Dockerfile & docker-compose.yml
└── Makefile                    # Automation commands
```


### System Architecture

#### Part 1: Offline RAG (Retrieval-Augmented Generation)

The project uses ChromaDB as a persistent vector database to store and retrieve
game information semantically. Game data from 15 JSON files is processed and
indexed with OpenAI embeddings (`text-embedding-3-small`), enabling natural
language queries like "racing games from the 90s" or "PlayStation exclusives".

**Key Components:**
- **VectorStoreManager:** ChromaDB wrapper with persistent storage
- **Document Processing:** JSON → formatted text + metadata → embeddings
- **Semantic Search:** Query → vector similarity → top-k results

#### Part 2: AI Agent Development

UdaPlay implements two agent architectures:

##### Basic Agent (agent.py)
Uses an **internal StateMachine** with three specialized tools in a dynamic workflow:

1. **retrieve_game** - Queries the vector database for relevant games
2. **evaluate_retrieval** - Uses LLM-as-judge to assess result quality
3. **game_web_search** - Falls back to Tavily API for current information

**Workflow:**
```
User Query → retrieve_game → evaluate_retrieval
    ↓
    ├─ High confidence → Generate answer from internal knowledge
    └─ Low confidence → game_web_search → Tavily API → Web results
```

The agent uses ShortTermMemory for session-based conversations and automatically
decides tool usage based on LLM reasoning.

##### Advanced Agent (advanced_agent.py)
Uses an **explicit StateMachine** where each tool is a predefined Step with
long-term memory capabilities:

**Workflow:**
```
User Query
    ↓
recall_memory → Search past memories for relevant information
    ↓
retrieve_game → Get games from ChromaDB
    ↓
evaluate_retrieval → LLM judges: sufficient?
    ↓
    ├─ Useful → synthesize_answer
    └─ Not useful → game_web_search → synthesize_answer
         ↓
save_memory → Persist Q&A in long-term vector storage
```

**Key Differences:**
- **Long-term Memory:** Persists question-answer pairs across sessions using
  LongTermMemory with vector database (vs. session-only ShortTermMemory)
- **Multi-user Support:** `owner` parameter isolates memories per user
- **Explicit Workflow:** Each step is predefined in the StateMachine for clear
  execution visibility
- **Memory Tools:** Factory functions create `save_memory` and `recall_memory`
  tools with closure over LongTermMemory instance


### License
The contents of this repository are covered under the [MIT License](LICENSE).
