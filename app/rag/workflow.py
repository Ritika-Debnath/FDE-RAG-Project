# ==============================================================================
# IMPORTS & GLOBAL INITIALIZATION
# ==============================================================================
import logging
from typing import Literal
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from app.core.config import get_settings
from app.rag.state import AgentState, RouteDecision, EvidenceGrade
from app.rag.vectorstore import get_retriever

logger = logging.getLogger(__name__)
settings = get_settings()

# Module-level singletons to avoid re-creating clients on every call
_llm = None
_web_search = None


# ==============================================================================
# CLIENT / TOOL FACTORIES
# ==============================================================================

def llm():
    # Lazily initialize and return the Groq chat model (temperature=0 for deterministic routing/grading)."""
    global _llm
    if _llm is None:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is missing")
        _llm = ChatGroq(
            model=settings.groq_model,
            temperature=0,
            api_key=settings.groq_api_key,
        )
    return _llm


def web_search_tool():
    # initialize and return the Tavily web search client for external fallback."""
    global _web_search
    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")
        _web_search = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _web_search


# ==============================================================================
# UTILITY HELPERS
# ==============================================================================

def add_trace(state: AgentState, message: str):
    # Append a human-readable execution step to the state's trace list for debugging/observability."""
    return [*state.get("trace", []), message]


# ==============================================================================
# NODE 1: ROUTER — Decide whether to use Private KB or Direct Answer
# ==============================================================================

def route_question(state: AgentState):
    router = llm().with_structured_output(RouteDecision, method="json_mode")
    decision = router.invoke(f"""
You route messages for an enterprise HR policy and employee support assistant.
Use kb for questions about company HR policies, leave, holidays, benefits, payroll,
remote work, attendance, onboarding, performance, expenses, travel, conduct, or employee support.
Use direct only for greetings, thanks, or casual chat that needs no company knowledge.
Question: {state['question']}
Return valid JSON like {{"route":"kb"}}.
""")
    return {"source_used": decision.route, "trace": add_trace(state, f"Router → {decision.route.upper()}")}


def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
    """Conditional edge: branch to KB retrieval if router chose 'kb', otherwise answer directly."""
    return "retrieve_kb" if state["source_used"] == "kb" else "direct_answer"


# ==============================================================================
# NODE 2: PRIVATE KB RETRIEVAL — Fetch relevant chunks from Pinecone (Gemini embeddings)
# ==============================================================================

def retrieve_kb(state: AgentState):
    # """Query the vector store retriever using the current query and store the resulting documents in state."""
    docs = get_retriever().invoke(state["current_query"])
    return {"kb_docs": docs, "trace": add_trace(state, f"Private KB retrieval → {len(docs)} chunks")}


# ==============================================================================
# NODE 3: KB EVIDENCE GRADER — Check if retrieved chunks actually answer the question
# ==============================================================================

def grade_kb(state: AgentState):
    # "Use the LLM as a grader to judge whether retrieved KB chunks are sufficient ('good') or not ('weak')."""
    grader = llm().with_structured_output(EvidenceGrade, method="json_mode")
    context = "\n\n".join(f"Source: {d.metadata.get('source','unknown')}\n{d.page_content}" for d in state["kb_docs"])
    grade = grader.invoke(f"""
You grade evidence for an enterprise HR policy and employee support assistant.
Question: {state['question']}
Private company HR KB evidence:\n{context}
Return good only if the evidence is sufficient to answer confidently and specifically.
Otherwise return weak. JSON: {{"grade":"good"}} or {{"grade":"weak"}}.
""")
    return {"kb_grade": grade.grade, "trace": add_trace(state, f"KB evidence grade → {grade.grade.upper()}")}


def after_kb(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
    """Conditional edge: if KB grade is 'good', generate answer from KB; otherwise fall back to web search."""
    return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"


# ==============================================================================
# NODE 4: WEB SEARCH FALLBACK — Query Tavily when private KB is insufficient
# ==============================================================================

def search_web(state: AgentState):
    # "Run Tavily search, format results into readable text, and collect web citations."""
    result = web_search_tool().invoke({"query": state["current_query"]})
    lines, citations = [], []
    if isinstance(result, dict):
        if result.get("answer"):
            lines.append("Search answer: " + result["answer"])
        for item in result.get("results", []):
            title, url, content = item.get("title", ""), item.get("url", ""), item.get("content", "")
            lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")
            citations.append({"title": title or url, "url": url, "type": "web"})
    else:
        lines.append(str(result))
    return {
        "web_results": "\n\n".join(lines),
        "citations": citations,
        "source_used": "web",
        "trace": add_trace(state, "Web fallback → Tavily search"),
    }


# ==============================================================================
# NODE 5: WEB EVIDENCE GRADER — Check if web results are good enough
# ==============================================================================

def grade_web(state: AgentState):
    # "Grade the web search evidence as 'good' or 'weak' using the LLM."""
    grader = llm().with_structured_output(EvidenceGrade, method="json_mode")
    grade = grader.invoke(f"""
Question: {state['question']}
Web evidence:\n{state['web_results']}
Return good if the evidence is sufficient and directly relevant; otherwise weak.
Return valid JSON like {{"grade":"good"}}.
""")
    return {"web_grade": grade.grade, "trace": add_trace(state, f"Web evidence grade → {grade.grade.upper()}")}


def after_web(state: AgentState) -> Literal["generate_from_web", "rewrite_query", "insufficient"]:
    """Conditional edge: if web grade is good → answer; if weak and retries remain → rewrite query; else stop."""
    if state["web_grade"] == "good":
        return "generate_from_web"
    if state["retry_count"] < settings.max_retries:
        return "rewrite_query"
    return "insufficient"


# ==============================================================================
# NODE 6: QUERY REWRITER — Improve the query and loop back for another attempt
# ==============================================================================

def rewrite_query(state: AgentState):
    # "Ask the LLM to rewrite the question with better HR/policy keywords, increment retry count, and loop back."""
    rewritten = llm().invoke(f"""
Rewrite this HR/employee-support question for better private knowledge retrieval and public web search.
Preserve intent, add useful HR/policy keywords, do not answer, return only the query.
Question: {state['question']}
""").content.strip()
    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(state, f"Query rewrite → {rewritten}"),
    }


# ==============================================================================
# NODE 7: FINAL ANSWER FROM PRIVATE KB
# ==============================================================================

def generate_from_kb(state: AgentState):
    # "Generate a grounded answer strictly from retrieved private KB chunks and build private KB citations."""
    context = "\n\n".join(f"[Source: {d.metadata.get('source','unknown')}]\n{d.page_content}" for d in state["kb_docs"])
    answer = llm().invoke(f"""
You are an enterprise HR policy and employee support copilot. Answer ONLY from the private company HR KB below.
Be concise, practical, respectful, and policy-grounded. If steps are present, present them clearly.
Do not invent policy details. Mention that the answer is based on the company's private knowledge base.
Question: {state['question']}\n\nPrivate KB:\n{context}
""").content
    citations = []
    seen = set()
    for d in state["kb_docs"]:
        src = d.metadata.get("source", "Private KB")
        if src not in seen:
            seen.add(src)
            citations.append({"title": src.split("/")[-1], "url": "", "type": "private_kb"})
    return {"answer": answer, "source_used": "private_kb", "citations": citations, "trace": add_trace(state, "Answer generation → PRIVATE KB")}


# ==============================================================================
# NODE 8: FINAL ANSWER FROM WEB SEARCH
# ==============================================================================

def generate_from_web(state: AgentState):
    # "Generate an answer strictly from web evidence, with an explicit disclaimer that it is external info."""
    answer = llm().invoke(f"""
You are an enterprise HR policy and employee support copilot. The private company HR KB was insufficient.
Answer ONLY from the web evidence below. Clearly say this is external public information and may require HR validation before being treated as company policy or employment guidance.
Question: {state['question']}\n\nWeb evidence:\n{state['web_results']}
""").content
    return {"answer": answer, "source_used": "web_search", "trace": add_trace(state, "Answer generation → WEB SEARCH")}


# ==============================================================================
# NODE 9: DIRECT ANSWER (NO RETRIEVAL) — Greetings / Casual Chat
# ==============================================================================

def direct_answer(state: AgentState):
    # ""Reply naturally without retrieval when the router determines the message is casual/non-KB."""
    answer = llm().invoke(f"Respond briefly and naturally to: {state['question']}").content
    return {"answer": answer, "source_used": "direct", "trace": add_trace(state, "Direct response → no retrieval")}


# ==============================================================================
# NODE 10: INSUFFICIENT EVIDENCE FALLBACK — Stop after max retries
# ==============================================================================

def insufficient(state: AgentState):
    # "Return a safe fallback message when neither KB nor web search yields reliable evidence after retries."""
    return {
        "answer": "I couldn't find enough reliable evidence in the company HR knowledge base or external search to answer confidently. Please contact the HR team or provide more details.",
        "source_used": "insufficient_evidence",
        "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
    }


# ==============================================================================
# GRAPH CONSTRUCTION — Wire all nodes and edges together
# ==============================================================================

def build_graph():
    # "Create the LangGraph StateGraph, register all nodes, define transitions, and compile it."""
    graph = StateGraph(AgentState)

    # Register every node function by name
    for name, fn in {
        "route_question": route_question,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb,
        "search_web": search_web,
        "grade_web": grade_web,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "insufficient": insufficient,
    }.items():
        graph.add_node(name, fn)

    # Entry point: always start at the router
    graph.add_edge(START, "route_question")

    # After routing: go to KB retrieval or direct answer
    graph.add_conditional_edges("route_question", route_after_router, {
        "retrieve_kb": "retrieve_kb", "direct_answer": "direct_answer"
    })

    # KB retrieval always flows into KB grading
    graph.add_edge("retrieve_kb", "grade_kb")

    # After KB grading: answer from KB if good, otherwise fall back to web search
    graph.add_conditional_edges("grade_kb", after_kb, {
        "generate_from_kb": "generate_from_kb", "search_web": "search_web"
    })

    # Web search always flows into web grading
    graph.add_edge("search_web", "grade_web")

    # After web grading: answer, rewrite & retry, or give up
    graph.add_conditional_edges("grade_web", after_web, {
        "generate_from_web": "generate_from_web", "rewrite_query": "rewrite_query", "insufficient": "insufficient"
    })

    # Corrective RAG loop: rewritten query goes back to KB retrieval for another attempt
    graph.add_edge("rewrite_query", "retrieve_kb")

    # Terminal nodes: all final answer paths end the graph
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("generate_from_web", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("insufficient", END)

    return graph.compile()


# Compiled graph instance used by the application
agent_graph = build_graph()


# ==============================================================================
# PUBLIC ENTRYPOINT — Invoke the agent with a user question
# ==============================================================================

def ask(question: str):
    # "Initialize the AgentState with defaults, run the graph, and return the final state (answer, citations, trace)."""
    initial: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": [],
    }
    return agent_graph.invoke(initial)