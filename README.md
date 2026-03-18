# LangGraph Code Agent

A minimal code-generation agent built with [LangGraph](https://github.com/langchain-ai/langgraph) and the [Anthropic Claude](https://www.anthropic.com) API.

## How it works

```
User task → Generate (Claude) → Execute (subprocess) → ✅ done
                  ↑                     |
                  └─── error? retry ────┘  (max 3 attempts)
```

1. **Generate** — Claude writes Python code for the given task.
2. **Execute** — the code runs in a sandboxed subprocess.
3. **Retry** — if there's an error, Claude sees it and tries to fix the code (up to 3 times).

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
```

## Usage

```bash
# Default task (Fibonacci)
python agent.py

# Custom task
python agent.py "Write a Caesar cipher encoder and test it with 'hello world'"

# Full demo suite (4 built-in tasks)
python agent.py --demo

# Interactive REPL — enter tasks one at a time
python agent.py --interactive
```
