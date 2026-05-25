from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

from nexusai.core.models import ResearchRequest

if TYPE_CHECKING:
    from nexusai.core.graph import ResearchGraph


class GraphState(TypedDict, total=False):
    request: ResearchRequest
    subqueries: list[str]
    retrieved_documents: list[Any]
    claims: list[Any]
    critique: Any
    ranked_evidence: list[Any]
    supervised_claims: list[Any]
    report: Any
    iteration: int
    trace: list[str]


def build_compiled_graph(research_graph: ResearchGraph) -> Any:
    from langgraph.graph import END, StateGraph

    workflow = StateGraph(GraphState)

    async def planner_node(state: GraphState) -> GraphState:
        request = state["request"]
        subqueries = await research_graph.planner.plan(request)
        trace = [*state.get("trace", []), f"planner:{len(subqueries)}"]
        return {**state, "subqueries": subqueries, "trace": trace}

    async def retrieval_node(state: GraphState) -> GraphState:
        request = state["request"]
        documents = await research_graph.retrievers.retrieve(
            state.get("subqueries", []),
            include_web=request.include_web,
            include_documents=request.include_documents,
            document_names=request.document_names,
        )
        all_documents = [*state.get("retrieved_documents", []), *documents]
        trace = [*state.get("trace", []), f"retrieval:{len(documents)}"]
        return {**state, "retrieved_documents": all_documents, "trace": trace}

    async def evidence_node(state: GraphState) -> GraphState:
        claims = await research_graph.extractor.extract(state.get("retrieved_documents", []))
        trace = [*state.get("trace", []), f"evidence:{len(claims)}"]
        return {**state, "claims": claims, "trace": trace}

    async def critic_node(state: GraphState) -> GraphState:
        request = state["request"]
        critique = await research_graph.critic.critique(request, state.get("claims", []))
        trace = [*state.get("trace", []), f"critic:{critique.confidence:.2f}"]
        return {**state, "critique": critique, "trace": trace}

    async def refine_node(state: GraphState) -> GraphState:
        critique = state["critique"]
        iteration = state.get("iteration", 1) + 1
        trace = [*state.get("trace", []), "refine"]
        return {
            **state,
            "iteration": iteration,
            "subqueries": critique.refinement_queries,
            "trace": trace,
        }

    async def ranking_node(state: GraphState) -> GraphState:
        ranked = await research_graph.ranker.rank(state.get("claims", []))
        trace = [*state.get("trace", []), f"ranking:{len(ranked)}"]
        return {**state, "ranked_evidence": ranked, "trace": trace}

    async def supervisor_node(state: GraphState) -> GraphState:
        claims = await research_graph.supervisor.resolve(state.get("ranked_evidence", []))
        trace = [*state.get("trace", []), f"supervisor:{len(claims)}"]
        return {**state, "supervised_claims": claims, "trace": trace}

    async def report_node(state: GraphState) -> GraphState:
        report = await research_graph.reporter.generate(
            state["request"],
            state.get("supervised_claims", []),
            state.get("ranked_evidence", []),
            iterations=state.get("iteration", 1),
        )
        trace = [*state.get("trace", []), "report"]
        return {**state, "report": report, "trace": trace}

    def critic_route(state: GraphState) -> str:
        critique = state["critique"]
        request = state["request"]
        if critique.is_sufficient or state.get("iteration", 1) >= request.max_iterations:
            return "ranking"
        return "refine"

    workflow.add_node("planner", planner_node)
    workflow.add_node("parallel_retrieval", retrieval_node)
    workflow.add_node("evidence_extractor", evidence_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("refine", refine_node)
    workflow.add_node("ranking", ranking_node)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("report_generator", report_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "parallel_retrieval")
    workflow.add_edge("parallel_retrieval", "evidence_extractor")
    workflow.add_edge("evidence_extractor", "critic")
    workflow.add_conditional_edges("critic", critic_route)
    workflow.add_edge("refine", "parallel_retrieval")
    workflow.add_edge("ranking", "supervisor")
    workflow.add_edge("supervisor", "report_generator")
    workflow.add_edge("report_generator", END)
    return workflow.compile()
