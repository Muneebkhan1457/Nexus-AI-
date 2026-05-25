from __future__ import annotations

from nexusai.agents.critic import CriticAgent
from nexusai.agents.evidence import EvidenceExtractionAgent
from nexusai.agents.planner import QueryPlannerAgent
from nexusai.agents.ranker import RankingAgent
from nexusai.agents.report import ReportGeneratorAgent
from nexusai.agents.retrievers import ParallelRetrievalAgents
from nexusai.agents.supervisor import SupervisorAgent
from nexusai.core.config import Settings, get_settings
from nexusai.core.llm import build_llm_client
from nexusai.core.models import ResearchReport, ResearchRequest, ResearchState
from nexusai.retrieval.documents import build_document_client
from nexusai.retrieval.web import build_web_client


class ResearchGraph:
    """LangGraph-compatible multi-agent workflow.

    The class keeps the orchestration explicit and dependency-light. The node boundaries mirror a
    LangGraph workflow, and the implementation can be swapped to compiled StateGraph nodes without
    changing the public API.
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        llm = build_llm_client(self.settings)
        self.planner = QueryPlannerAgent(llm)
        self.retrievers = ParallelRetrievalAgents(
            web=build_web_client(self.settings),
            documents=build_document_client(self.settings.documents_path),
        )
        self.extractor = EvidenceExtractionAgent(llm)
        self.critic = CriticAgent(llm, self.settings.min_confidence_threshold)
        self.ranker = RankingAgent()
        self.supervisor = SupervisorAgent()
        self.reporter = ReportGeneratorAgent(llm)
        self._compiled_graph = None

    async def run(self, request: ResearchRequest) -> ResearchReport:
        try:
            from nexusai.core.langgraph_runtime import build_compiled_graph

            if self._compiled_graph is None:
                self._compiled_graph = build_compiled_graph(self)
            result = await self._compiled_graph.ainvoke(
                {"request": request, "iteration": 1, "trace": ["start"]}
            )
            return result["report"]
        except ImportError:
            return await self._run_explicit(request)

    async def _run_explicit(self, request: ResearchRequest) -> ResearchReport:
        state = ResearchState(request=request)
        state.trace.append("start")

        state.subqueries = await self.planner.plan(request)
        state.trace.append(f"planner:{len(state.subqueries)}")

        while state.iteration <= request.max_iterations:
            documents = await self.retrievers.retrieve(
                state.subqueries,
                include_web=request.include_web,
                include_documents=request.include_documents,
                document_names=request.document_names,
            )
            state.retrieved_documents.extend(documents)
            state.trace.append(f"retrieval:{len(documents)}")

            state.claims = await self.extractor.extract(state.retrieved_documents)
            state.trace.append(f"evidence:{len(state.claims)}")

            state.critique = await self.critic.critique(request, state.claims)
            state.trace.append(f"critic:{state.critique.confidence:.2f}")

            if state.critique.is_sufficient or state.iteration >= request.max_iterations:
                break

            state.subqueries = state.critique.refinement_queries
            state.iteration += 1
            state.trace.append("refine")

        state.ranked_evidence = await self.ranker.rank(state.claims)
        state.trace.append(f"ranking:{len(state.ranked_evidence)}")

        state.supervised_claims = await self.supervisor.resolve(state.ranked_evidence)
        state.trace.append(f"supervisor:{len(state.supervised_claims)}")

        state.report = await self.reporter.generate(
            request,
            state.supervised_claims,
            state.ranked_evidence,
            iterations=state.iteration,
        )
        state.trace.append("report")
        return state.report


async def run_research(request: ResearchRequest, settings: Settings | None = None) -> ResearchReport:
    graph = ResearchGraph(settings)
    return await graph.run(request)
