# DSPy Demos

Complete, runnable demo scripts for the DSPy presentation. Each script exercises core DSPy concepts across multiple LLM providers.

## Prerequisites

```bash
pip install -U dspy
```

## Environment Variables

Set your API keys before running:

```bash
# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
$env:ANTHROPIC_API_KEY = "sk-ant-..."
$env:GOOGLE_API_KEY = "AIza..."

# Linux/Mac
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AIza..."
```

## Scripts

| Script | What It Demonstrates | Duration |
|--------|---------------------|----------|
| `01_basics_and_signatures.py` | Signatures, Predict, ChainOfThought, typed outputs | ~30 sec |
| `02_multi_provider_comparison.py` | Same program across OpenAI, Anthropic, Gemini | ~60 sec |
| `03_modules_and_composition.py` | Module composition, custom programs, control flow | ~30 sec |
| `04_rag_pipeline.py` | RAG with retrieval, evaluation, and optimization | ~3 min |
| `05_agent_and_tools.py` | ReAct agent with tool use across providers | ~60 sec |
| `06_optimization_before_after.py` | Full optimization pipeline showing before/after scores | ~5 min |
| `run_all.py` | Runs all demos in sequence | ~10 min |

## Running

```bash
# Run individual demos
python demos/01_basics_and_signatures.py
python demos/02_multi_provider_comparison.py

# Run all demos
python demos/run_all.py
```
