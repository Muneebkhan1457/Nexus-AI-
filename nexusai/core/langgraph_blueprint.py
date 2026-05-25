from __future__ import annotations

from typing import Any


def build_langgraph_blueprint() -> dict[str, Any]:
    """Return a serializable blueprint of the intended LangGraph topology.

    This keeps the architecture inspectable even in environments where the optional runtime graph
    compilation is not needed for tests or demos.
    """

    return {
        "nodes": [
            "planner",
            "parallel_retrieval",
            "evidence_extractor",
            "critic",
            "ranking",
            "supervisor",
            "report_generator",
        ],
        "edges": [
            ["planner", "parallel_retrieval"],
            ["parallel_retrieval", "evidence_extractor"],
            ["evidence_extractor", "critic"],
            ["critic", "ranking"],
            ["critic", "parallel_retrieval", "when_low_confidence"],
            ["ranking", "supervisor"],
            ["supervisor", "report_generator"],
        ],
    }
