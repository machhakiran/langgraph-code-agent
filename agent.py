"""
Simple Code Agent using LangGraph + Claude

The agent can:
- Write code based on a prompt
- Execute the code in a sandboxed subprocess
- Reflect on errors and retry (up to MAX_ATTEMPTS times)

Usage:
    python agent.py "your task"          # single task
    python agent.py --demo               # run built-in demo suite
"""

import re
import subprocess
import sys
import textwrap
import time
from typing import Annotated, TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-6"
MAX_ATTEMPTS = 3

SYSTEM_PROMPT = """You are a coding assistant. When asked to complete a task:
1. Write clean, runnable Python code.
2. Output ONLY the code block — no explanations outside it.
3. Use markdown fenced code blocks: ```python ... ```
4. If you see an error from a previous attempt, fix it and try again.
"""

DEMO_TASKS = [
    "Write a function that returns the first N Fibonacci numbers and print the first 10.",
    "Implement a simple Caesar cipher. Encode 'hello world' with shift 3 and decode it back.",
    "Generate a 5x5 multiplication table and print it neatly aligned.",
    "Write a function to check if a string is a palindrome and test it with 5 examples.",
]


# ── ANSI colours ─────────────────────────────────────────────────────────────

BOLD  = "\033[1m"
CYAN  = "\033[36m"
GREEN = "\033[32m"
RED   = "\033[31m"
YELLOW = "\033[33m"
RESET = "\033[0m"

def banner(text: str, colour: str = CYAN) -> None:
    bar = "─" * 60
    print(f"\n{colour}{BOLD}{bar}{RESET}")
    print(f"{colour}{BOLD}  {text}{RESET}")
    print(f"{colour}{BOLD}{bar}{RESET}")

def step(label: str, colour: str = YELLOW) -> None:
    print(f"\n{colour}▶ {label}{RESET}")

def info(text: str) -> None:
    print(f"  {text}")


# ── State ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    code: str
    output: str
    error: str
    attempts: int


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_code(text: str) -> str:
    """Pull the first ```python block out of a model response."""
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL)
    return textwrap.dedent(match.group(1)).strip() if match else text.strip()


def run_code(code: str) -> tuple[str, str]:
    """Execute code in a sandboxed subprocess; return (stdout, stderr)."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return result.stdout.strip(), result.stderr.strip()


# ── Nodes ─────────────────────────────────────────────────────────────────────

def generate(state: AgentState) -> AgentState:
    """Ask Claude to write (or fix) code."""
    attempt = state.get("attempts", 0) + 1
    if state.get("error") and state.get("code"):
        step(f"Attempt {attempt}/{MAX_ATTEMPTS} — asking Claude to fix the error …", RED)
    else:
        step(f"Attempt {attempt}/{MAX_ATTEMPTS} — asking Claude to write code …")

    messages = [{"role": m.type, "content": m.content} for m in state["messages"]]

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

    info(f"Generated {len(code.splitlines())} lines of code.")

    return {
        **state,
        "messages": state["messages"] + [{"role": "assistant", "content": reply}],
        "code": code,
        "error": "",
        "attempts": attempt,
    }


def execute(state: AgentState) -> AgentState:
    """Run the generated code and capture results."""
    step("Executing code …")
    stdout, stderr = run_code(state["code"])

    if stderr:
        info(f"{RED}Error:{RESET} {stderr.splitlines()[0]}")
    else:
        info(f"{GREEN}Success!{RESET}")

    return {**state, "output": stdout, "error": stderr}


def should_retry(state: AgentState) -> str:
    if state["error"] and state["attempts"] < MAX_ATTEMPTS:
        return "generate"
    return END


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("generate", generate)
    graph.add_node("execute", execute)

    graph.add_edge(START, "generate")
    graph.add_edge("generate", "execute")
    graph.add_conditional_edges(
        "execute", should_retry, {"generate": "generate", END: END}
    )
    return graph.compile()


# ── Public API ────────────────────────────────────────────────────────────────

def run(task: str) -> dict:
    """Run the agent on a single task and return the final state."""
    app = build_graph()
    initial: AgentState = {
        "messages": [{"role": "user", "content": task}],
        "code": "",
        "output": "",
        "error": "",
        "attempts": 0,
    }

    banner(f"Task: {task}")
    t0 = time.perf_counter()
    final = app.invoke(initial)
    elapsed = time.perf_counter() - t0

    print(f"\n{BOLD}── Generated code ──────────────────────────────────────{RESET}")
    for line in final["code"].splitlines():
        print(f"  {line}")

    if final["output"]:
        print(f"\n{GREEN}{BOLD}── Output ──────────────────────────────────────────────{RESET}")
        for line in final["output"].splitlines():
            print(f"  {line}")

    if final["error"]:
        print(f"\n{RED}{BOLD}── Failed after {final['attempts']} attempt(s) ──────────────{RESET}")
        print(f"  {final['error'].splitlines()[0]}")

    status = f"{GREEN}✓ passed{RESET}" if not final["error"] else f"{RED}✗ failed{RESET}"
    print(f"\n  {status}  ·  {final['attempts']} attempt(s)  ·  {elapsed:.1f}s")

    return final


def demo() -> None:
    """Run the built-in demo suite."""
    banner("LangGraph Code Agent — Demo", CYAN)
    print(f"  Model : {MODEL}")
    print(f"  Tasks : {len(DEMO_TASKS)}")

    results = []
    for i, task in enumerate(DEMO_TASKS, 1):
        print(f"\n\n{'#'*60}")
        print(f"  Demo {i}/{len(DEMO_TASKS)}")
        final = run(task)
        results.append(final)

    # Summary
    banner("Demo Summary", CYAN)
    passed = sum(1 for r in results if not r["error"])
    for i, (task, r) in enumerate(zip(DEMO_TASKS, results), 1):
        icon = f"{GREEN}✓{RESET}" if not r["error"] else f"{RED}✗{RESET}"
        print(f"  {icon}  [{i}] {task[:55]}…")
    print(f"\n  {passed}/{len(results)} tasks passed\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def interactive() -> None:
    """REPL loop — type tasks one at a time, 'quit' to exit."""
    banner("LangGraph Code Agent — Interactive Mode", CYAN)
    print("  Type a coding task and press Enter. Type 'quit' to exit.\n")
    while True:
        try:
            task = input(f"{CYAN}{BOLD}task> {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not task:
            continue
        if task.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break
        run(task)


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    elif "--interactive" in sys.argv or "-i" in sys.argv:
        interactive()
    else:
        task = " ".join(a for a in sys.argv[1:] if a not in {"--demo", "--interactive", "-i"}) or DEMO_TASKS[0]
        run(task)
