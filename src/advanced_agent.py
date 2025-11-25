"""Advanced Agent with Explicit StateMachine and Long-term Memory.

This module implements an advanced research agent where each tool is a predefined
step in an explicit StateMachine workflow. This provides clear execution visibility
and long-term memory capabilities.

Author: ucaiado, udacity
"""

from typing import TypedDict, Optional, List, Union
import json

from state_machine import StateMachine, Step, EntryPoint, Termination, Run
from llm import LLM
from memory import LongTermMemory, MemoryFragment
from vector_db import VectorStoreManager
from tooling import Tool
from tools import retrieve_game, evaluate_retrieval, game_web_search
from config import get_openai_api_key, OpenAIConfs, TemperatureSetting


# Define the state schema
class ResearchState(TypedDict, total=False):
    user_query: str  # The user's research question
    owner: str  # User identifier for memory ownership
    session_id: str  # Session identifier
    memory_results: Optional[str]  # Results from memory search
    retrieved_docs: Optional[str]  # Results from vector DB
    retrieval_useful: bool  # Whether retrieval is sufficient
    evaluation_notes: Optional[str]  # Evaluation explanation
    web_results: Optional[str]  # Results from web search
    final_answer: Optional[str]  # Synthesized answer


def build_memory_registration_tool(
    ltm: LongTermMemory, owner: str, namespace: str = "answers"
):
    """
    Create a tool for saving memories to long-term storage.

    Factory function that creates a pre-configured tool for storing
    question-answer pairs in long-term memory for future retrieval.

    Args:
        ltm: LongTermMemory instance
        owner: User identifier for memory ownership
        namespace: Logical grouping for memories (default: "answers")

    Returns:
        Tool configured for memory registration
    """

    def _register(content: str) -> str:
        """Save content to long-term memory."""
        ltm.register(MemoryFragment(content=content, owner=owner, namespace=namespace))
        return "Memory saved successfully"

    return Tool(
        func=_register,
        name="save_memory",
        description=(
            "Save important information to long-term memory for future use.\n"
            "Args:\n"
            "    content: The information to save (e.g., question-answer pairs)"
        ),
    )


def build_memory_search_tool(
    ltm: LongTermMemory, owner: str, namespace: str = "answers"
):
    """
    Create a tool for searching long-term memory.

    Factory function that creates a pre-configured tool for retrieving
    relevant memories based on semantic similarity.

    Args:
        ltm: LongTermMemory instance
        owner: User identifier for memory ownership
        namespace: Logical grouping to search within (default: "answers")

    Returns:
        Tool configured for memory search
    """

    def _search(query: str) -> str:
        """Search long-term memory for relevant information."""
        result = ltm.search(query_text=query, owner=owner, namespace=namespace, limit=3)

        if not result.fragments:
            return "No relevant memories found"

        # Format results
        memories = []
        for frag, dist in zip(result.fragments, result.metadata.get("distances", [])):
            memories.append(
                {
                    "content": frag.content,
                    "timestamp": frag.timestamp,
                    "relevance": f"{(1 - dist):.3f}"
                    if isinstance(dist, float)
                    else "unknown",
                }
            )

        return json.dumps(memories, indent=2)

    return Tool(
        func=_search,
        name="recall_memory",
        description=(
            "Search long-term memory for relevant past information.\n"
            "Args:\n"
            "    query: Search query to find related memories"
        ),
    )


class AdvancedResearchAgent:
    """
    Advanced research agent with explicit StateMachine workflow.

    This agent implements a predefined workflow where each tool (retrieve,
    evaluate, web search, memory) is a distinct step in the StateMachine.
    This provides clear execution visibility and long-term memory capabilities.

    Unlike the basic Agent class (which uses ShortTermMemory for session-based
    conversations), this advanced agent uses LongTermMemory to persist question-answer
    pairs in a vector database across sessions. The 'owner' parameter enables multi-user
    support by isolating memories per user.

    Workflow:
        recall_memory → retrieve_game → evaluate_retrieval
        → [useful? synthesize : web_search → synthesize]
        → save_memory → termination
    """

    def __init__(
        self,
        owner: str = "default_user",
        model_name: Union[str, OpenAIConfs] = OpenAIConfs.GPT_4O_MINI,
        temperature: float = TemperatureSetting.CREATIVE,
    ):
        """
        Initialize the advanced research agent

        Args:
            owner: User identifier for long-term memory isolation. This ensures that
                   memories are stored and retrieved on a per-user basis, preventing
                   cross-contamination in multi-user environments (default: "default_user")
            model_name: Name/identifier of the LLM model to use (accepts str or OpenAIConfs enum)
            temperature: Temperature parameter for LLM (default: TemperatureSetting.CREATIVE)
        """
        self.owner = owner
        self.model_name = model_name
        self.temperature = temperature

        # Initialize long-term memory
        openai_api_key = get_openai_api_key()
        vector_manager = VectorStoreManager(
            openai_api_key=openai_api_key, persist_directory="/app/docs/chromadb"
        )
        self.ltm = LongTermMemory(vector_manager)

        # Create memory tools
        self.memory_save_tool = build_memory_registration_tool(self.ltm, owner)
        self.memory_recall_tool = build_memory_search_tool(self.ltm, owner)

        # Create the explicit state machine
        self.workflow = self._create_workflow()

    def _recall_memory_step(self, state: ResearchState) -> ResearchState:
        """Step logic: Search long-term memory for relevant information"""
        query = state["user_query"]
        memory_results = self.memory_recall_tool.func(query=query)

        return {"memory_results": memory_results}

    def _retrieve_game_step(self, state: ResearchState) -> ResearchState:
        """Step logic: Retrieve relevant games from vector database"""
        query = state["user_query"]
        result = retrieve_game(query=query, n_results=5)

        # Format results as string for evaluation
        retrieved_docs = json.dumps(result.get("games", []), indent=2)

        return {"retrieved_docs": retrieved_docs}

    def _evaluate_retrieval_step(self, state: ResearchState) -> ResearchState:
        """Step logic: Evaluate whether retrieved documents are sufficient"""
        question = state["user_query"]
        retrieved_docs = state.get("retrieved_docs", "")

        evaluation = evaluate_retrieval(
            question=question, retrieved_docs=retrieved_docs
        )

        return {
            "retrieval_useful": evaluation.get("useful", False),
            "evaluation_notes": evaluation.get("description", ""),
        }

    def _web_search_step(self, state: ResearchState) -> ResearchState:
        """Step logic: Search the web for additional information (fallback)"""
        query = state["user_query"]
        result = game_web_search(query=query)

        # Format web results
        web_results = json.dumps(
            {"answer": result.get("answer", ""), "sources": result.get("sources", [])},
            indent=2,
        )

        return {"web_results": web_results}

    def _synthesize_answer_step(self, state: ResearchState) -> ResearchState:
        """Step logic: Synthesize final answer using all available context"""
        # Initialize LLM
        llm = LLM(model=self.model_name, temperature=self.temperature)

        # Gather all context
        context_parts: List[str] = []

        if (
            state.get("memory_results")
            and "No relevant memories" not in state["memory_results"]
        ):
            context_parts.append(f"Past Memories:\n{state['memory_results']}")

        if state.get("retrieved_docs"):
            context_parts.append(f"Internal Database:\n{state['retrieved_docs']}")

        if state.get("web_results"):
            context_parts.append(f"Web Search Results:\n{state['web_results']}")

        context_str = (
            "\n\n".join(context_parts)
            if context_parts
            else "No additional context available"
        )

        # Create synthesis prompt
        prompt = f"""You are UdaPlay, an AI research assistant for the video game industry.

Answer the following question using the provided context. Be specific and cite your sources.

Question: {state["user_query"]}

Context:
{context_str}

Provide a clear, informative answer. If the information comes from the internal database,
mention it. If from web search, cite that. If from past memories, acknowledge that too."""

        response = llm.invoke(prompt)

        return {"final_answer": response.content}

    def _save_memory_step(self, state: ResearchState) -> ResearchState:
        """Step logic: Save the question-answer pair to long-term memory"""
        question = state["user_query"]
        answer = state.get("final_answer", "")

        # Create summary for memory
        summary = f"Q: {question}\nA: {answer}"

        # Save to long-term memory
        self.memory_save_tool.func(content=summary)

        return {}

    def _create_workflow(self) -> StateMachine[ResearchState]:
        """Create the explicit StateMachine workflow with tool steps."""
        machine = StateMachine[ResearchState](ResearchState)

        # Create all steps
        entry = EntryPoint[ResearchState]()
        recall_step = Step[ResearchState]("recall_memory", self._recall_memory_step)
        retrieve_step = Step[ResearchState]("retrieve_game", self._retrieve_game_step)
        evaluate_step = Step[ResearchState](
            "evaluate_retrieval", self._evaluate_retrieval_step
        )
        web_search_step = Step[ResearchState]("game_web_search", self._web_search_step)
        synthesize_step = Step[ResearchState](
            "synthesize_answer", self._synthesize_answer_step
        )
        save_memory_step = Step[ResearchState]("save_memory", self._save_memory_step)
        termination = Termination[ResearchState]()

        # Add all steps to machine
        machine.add_steps(
            [
                entry,
                recall_step,
                retrieve_step,
                evaluate_step,
                web_search_step,
                synthesize_step,
                save_memory_step,
                termination,
            ]
        )

        # Define workflow transitions
        machine.connect(entry, recall_step)
        machine.connect(recall_step, retrieve_step)
        machine.connect(retrieve_step, evaluate_step)

        # Conditional branching: if retrieval is useful, skip web search
        def route_after_evaluation(state: ResearchState):
            if state.get("retrieval_useful"):
                return synthesize_step
            return web_search_step

        machine.connect(
            evaluate_step, [synthesize_step, web_search_step], route_after_evaluation
        )
        machine.connect(web_search_step, synthesize_step)
        machine.connect(synthesize_step, save_memory_step)
        machine.connect(save_memory_step, termination)

        return machine

    def invoke(self, query: str, session_id: Optional[str] = None) -> Run:
        """
        Execute the research workflow for a query

        Args:
            query: The user's query to process
            session_id: Optional session identifier (uses "default" if None)

        Returns:
            The final run object after processing
        """
        session_id = session_id or "default"

        initial_state: ResearchState = {
            "user_query": query,
            "owner": self.owner,
            "session_id": session_id,
        }

        run_object = self.workflow.run(initial_state)
        return run_object

    def get_final_answer(self, run: Run) -> str:
        """
        Extract the final answer from a run

        Args:
            run: Run object from invoke()

        Returns:
            The final synthesized answer
        """
        final_state = run.get_final_state()
        return final_state.get("final_answer", "No answer generated")
