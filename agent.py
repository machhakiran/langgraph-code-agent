"""
Simple Code Agent using LangGraph + Claude

The agent can:
- Write code based on a prompt
- Execute the code in a sandboxed subprocess
- Reflect on errors and retry
"""

import subprocess
import sys
import textwrap
from typing import Annotated, TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are a coding assistant. When asked to complete a task:
1. Write clean, runnable Python code.
2. Output ONLY the code block — no explanations outside it.
3. Use markdown fenced code blocks: ```python ... ```
4. If you see an error from a previous attempt, fix it and try again.
"""


# ── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    code: str
    output: str
    error: str
    attempts: int


# ── Helpers ──────────────────────────────────────────────────────────────────

def extract_code(text: str) -> str:
    """Pull the first ```python block out of a model response."""
    import re
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL)
    return textwrap.dedent(match.group(1)).strip() if match else text.strip()


def run_code(code: str) -> tuple[str, str]:
    """Execute code in a subprocess; return (stdout, stderr)."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return result.stdout.strip(), result.stderr.strip()


# ── Nodes ────────────────────────────────────────────────────────────────────

def generate(state: AgentState) -> AgentState:
    """Ask Claude to write (or fix) code."""
    messages = [{"role": m.type, "content": m.content} for m in state["messages"]]

    # If there was an error on a previous attempt, append it so Claude can fix
    if state.get("error") and state.get("code"):
        messages.append({
            "role": "user",
            "content": (
                f"The code raised an error:\n```\n{state['error']}\n```\n"
                f"The code was:\n```python\n{state['code']}\n```\n"
                "Please fix it."
            ),
        })

    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    reply = response.content[0].text
    code = extract_code(reply)

    return {
        **state,
        "messages": state["messages"] + [{"role": "assistant", "content": reply}],
        "code": code,
        "error": "",
        "attempts": state.get("attempts", 0) + 1,
    }


def execute(state: AgentState) -> AgentState:
    """Run the generated code and capture results."""
    stdout, stderr = run_code(state["code"])
    return {**state, "output": stdout, "error": stderr}


def should_retry(state: AgentState) -> str:
    """Decide whether to retry (up to 3 attempts) or finish."""
    if state["error"] and state["attempts"] < 3:
        return "generate"
    return END


# ── Graph ────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("generate", generate)
    graph.add_node("execute", execute)

    graph.add_edge(START, "generate")
    graph.add_edge("generate", "execute")
    graph.add_conditional_edges("execute", should_retry, {"generate": "generate", END: END})

    return graph.compile()


# ── Entry point ──────────────────────────────────────────────────────────────

def run(task: str) -> None:
    app = build_graph()
    initial: AgentState = {
        "messages": [{"role": "user", "content": task}],
        "code": "",
        "output": "",
        "error": "",
        "attempts": 0,
    }

    print(f"\n{'='*60}")
    print(f"Task: {task}")
    print("=" * 60)

    final = app.invoke(initial)

    print(f"\n--- Generated code (attempt {final['attempts']}) ---")
    print(final["code"])

    if final["output"]:
        print(f"\n--- Output ---\n{final['output']}")
    if final["error"]:
        print(f"\n--- Error (gave up after {final['attempts']} attempts) ---\n{final['error']}")


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else (
        "Write a function that returns the first N Fibonacci numbers "
        "and print the first 10."
    )
    run(task)
