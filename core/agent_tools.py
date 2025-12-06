from typing import List
from dataclasses import dataclass

from langchain_core.tools import Tool
from langchain_core.documents import Document


@dataclass
class ToolResult:
    name: str
    content: str


def make_retriever_tool(retriever) -> Tool:
    def _run(query: str) -> str:
        docs: List[Document] = retriever.get_relevant_documents(query)
        text = "\n\n".join([
            f"Source[{i+1}] (page {d.metadata.get('page', '?')}, file {d.metadata.get('source', 'unknown')}):\n" + d.page_content
            for i, d in enumerate(docs)
        ])
        return text

    return Tool(name="retriever", func=_run, description="Retrieve relevant study material chunks for a query")


def make_summarizer_tool() -> Tool:
    def _run(text: str) -> str:
        # naive heuristic summary
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        bullet_points = lines[:8]
        return "\n".join(["Key Points:"] + [f"- {bp}" for bp in bullet_points])

    return Tool(name="summarizer", func=_run, description="Summarize retrieved content into key points")


def make_solver_tool() -> Tool:
    def _run(text: str) -> str:
        # Placeholder: step-by-step structuring
        steps = [
            "Identify knowns and unknowns",
            "List relevant formulas",
            "Write down given values",
            "Substitute and compute step-by-step",
            "Check units and reasonableness",
        ]
        return "\n".join(["Suggested Approach:"] + [f"Step {i+1}: {s}" for i, s in enumerate(steps)])

    return Tool(name="step_solver", func=_run, description="Guide step-by-step approach for numericals")