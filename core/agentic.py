from typing import List, Dict
from dataclasses import dataclass

from core.llm import generate_answer
from langchain_core.tools import Tool


@dataclass
class SimpleAgent:
    tokenizer: any
    model: any
    device: str
    tools: Dict[str, Tool]

    def run(self, query: str) -> str:
        tool_descriptions = "\n".join([f"- {name}: {tool.description}" for name, tool in self.tools.items()])
        selection_prompt = f"""
You are an agent for JEE/NEET tutoring. Decide which tools to use for the student's query.
Available tools:
{tool_descriptions}

Rules:
- If the query is conceptual/definition/formula, include retriever and summarizer.
- If the query is a numerical problem, include retriever and step_solver.
- If unsure, include retriever, summarizer, and step_solver.

Respond ONLY with a single line starting with:
TOOLS: <comma-separated tool names>

Query: {query}
"""
        selection = generate_answer(self.tokenizer, self.model, self.device, selection_prompt, max_new_tokens=128)
        selected = []
        for line in selection.splitlines():
            if line.strip().lower().startswith("tools:"):
                selected = [t.strip() for t in line.split(":", 1)[1].split(",") if t.strip()]
                break
        if not selected:
            # Fallback heuristic
            q = query.lower()
            if any(k in q for k in ["solve", "calculate", "find", "numerical", "question", "mcq"]):
                selected = ["retriever", "step_solver"]
            else:
                selected = ["retriever", "summarizer"]

        retrieved_text = ""
        if "retriever" in self.tools and "retriever" in selected:
            retrieved_text = self.tools["retriever"].invoke(query)

        tool_outputs = []
        for name in selected:
            if name == "summarizer" and "summarizer" in self.tools:
                tool_outputs.append(self.tools["summarizer"].invoke(retrieved_text))
            elif name in ("step_solver", "solver") and "step_solver" in self.tools:
                tool_outputs.append(self.tools["step_solver"].invoke(retrieved_text))

        context_block = "\n\n".join([retrieved_text] + tool_outputs)
        answer_prompt = f"""
You are EduMentor AI, a helpful tutor for JEE/NEET students.
Use the provided context to produce an accurate, syllabus-aligned, step-by-step explanation.
Cite key sources by numbering if possible.

Question: {query}

Context:\n{context_block}

Answer in a structured way with headings and bullet points.
"""
        return generate_answer(self.tokenizer, self.model, self.device, answer_prompt)


def build_langchain_agent(tokenizer, model, device, tools: List[Tool]) -> SimpleAgent:
    tool_map = {t.name: t for t in tools}
    return SimpleAgent(tokenizer=tokenizer, model=model, device=device, tools=tool_map)