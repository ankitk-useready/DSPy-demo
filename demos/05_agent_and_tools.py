"""
DSPy Demo 05: Agent with Tool Use
====================================
Demonstrates:
- dspy.ReAct agent with custom Python tools
- Tools defined as plain functions (no wrapper classes)
- Agent reasoning trace (Thought/Action/Observation)
- Multi-provider agent comparison

Prerequisites: pip install -U dspy
Environment:  OPENAI_API_KEY must be set. ANTHROPIC_API_KEY and GOOGLE_API_KEY optional.
"""

import os
import sys
import time
import math
import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import dspy


def check_api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        sys.exit(1)


def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


# ======================================================================
# Tool Definitions (plain Python functions, no wrappers needed)
# ======================================================================

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt, sin, cos, pi, e.
    Example: calculator('2 * 3 + 4') returns '10'"""
    allowed_names = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "pi": math.pi,
        "e": math.e,
        "abs": abs,
        "round": round,
        "pow": pow,
    }
    try:
        # Safe evaluation with restricted names
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def get_current_datetime() -> str:
    """Get the current date and time in ISO format."""
    return datetime.now().isoformat()


def lookup_country_info(country: str) -> str:
    """Look up basic information about a country including capital, population, and continent."""
    data = {
        "france": {"capital": "Paris", "population": "67.75 million", "continent": "Europe", "currency": "Euro"},
        "japan": {"capital": "Tokyo", "population": "125.7 million", "continent": "Asia", "currency": "Yen"},
        "brazil": {"capital": "Brasilia", "population": "214 million", "continent": "South America", "currency": "Real"},
        "australia": {"capital": "Canberra", "population": "26 million", "continent": "Oceania", "currency": "Australian Dollar"},
        "kenya": {"capital": "Nairobi", "population": "54 million", "continent": "Africa", "currency": "Kenyan Shilling"},
        "canada": {"capital": "Ottawa", "population": "40 million", "continent": "North America", "currency": "Canadian Dollar"},
        "germany": {"capital": "Berlin", "population": "83 million", "continent": "Europe", "currency": "Euro"},
        "india": {"capital": "New Delhi", "population": "1.4 billion", "continent": "Asia", "currency": "Indian Rupee"},
    }
    info = data.get(country.lower())
    if info:
        return json.dumps(info)
    return f"No data found for '{country}'. Available: {', '.join(data.keys())}"


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between common units. Supports: km/miles, kg/lbs, celsius/fahrenheit, meters/feet."""
    conversions = {
        ("km", "miles"): lambda x: x * 0.621371,
        ("miles", "km"): lambda x: x * 1.60934,
        ("kg", "lbs"): lambda x: x * 2.20462,
        ("lbs", "kg"): lambda x: x * 0.453592,
        ("celsius", "fahrenheit"): lambda x: x * 9/5 + 32,
        ("fahrenheit", "celsius"): lambda x: (x - 32) * 5/9,
        ("meters", "feet"): lambda x: x * 3.28084,
        ("feet", "meters"): lambda x: x * 0.3048,
    }
    key = (from_unit.lower(), to_unit.lower())
    if key in conversions:
        result = conversions[key](value)
        return f"{value} {from_unit} = {result:.4f} {to_unit}"
    return f"Cannot convert from {from_unit} to {to_unit}. Supported: km/miles, kg/lbs, celsius/fahrenheit, meters/feet"


TOOLS = [calculator, get_current_datetime, lookup_country_info, convert_units]


def main():
    check_api_key()

    # ------------------------------------------------------------------
    section("1. Basic ReAct Agent with Calculator")
    # ------------------------------------------------------------------
    lm = dspy.LM("openai/gpt-4o-mini", cache=False)
    dspy.configure(lm=lm)

    agent = dspy.ReAct("question -> answer", tools=[calculator])

    question = "What is the square root of 144 plus 3 raised to the 4th power?"
    print(f"  Question: {question}")
    result = agent(question=question)
    print(f"  Answer:   {result.answer}")
    expected = math.sqrt(144) + 3**4
    print(f"  Expected: {expected}")

    # ------------------------------------------------------------------
    section("2. Multi-Tool Agent")
    # ------------------------------------------------------------------
    agent = dspy.ReAct("question -> answer", tools=TOOLS)

    questions = [
        "What is the capital of Japan, and what is its population in millions multiplied by 2?",
        "Convert 100 kilometers to miles, then calculate the square root of that result.",
        "What is the population of France? Convert 37 celsius to fahrenheit.",
    ]

    for q in questions:
        print(f"  Question: {q}")
        try:
            result = agent(question=q)
            print(f"  Answer:   {result.answer}")
        except Exception as e:
            print(f"  Error:    {e}")
        print()

    # ------------------------------------------------------------------
    section("3. Multi-Provider Agent Comparison")
    # ------------------------------------------------------------------
    providers = {}
    if os.environ.get("OPENAI_API_KEY"):
        providers["OpenAI GPT-4o-mini"] = ("openai/gpt-4o-mini", {})
    if os.environ.get("ANTHROPIC_API_KEY"):
        providers["Anthropic Claude Sonnet"] = ("anthropic/claude-sonnet-4-20250514", {})
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        providers["Google Gemini Flash"] = ("gemini/gemini-2.5-flash", {"api_key": gemini_key})

    question = (
        "I need to know: What is the capital and population of Germany? "
        "Then calculate what 15% of that population number (in millions) is."
    )
    print(f"  Question: {question}\n")

    for name, (model_string, extra_kwargs) in providers.items():
        dspy.configure(lm=dspy.LM(model_string, cache=False, num_retries=1, **extra_kwargs))
        agent = dspy.ReAct("question -> answer", tools=TOOLS)

        start = time.time()
        try:
            result = agent(question=question)
            elapsed = time.time() - start
            print(f"  --- {name} ({elapsed:.2f}s) ---")
            print(f"  Answer: {result.answer}")
        except Exception as e:
            elapsed = time.time() - start
            print(f"  --- {name} ({elapsed:.2f}s) ---")
            print(f"  Error: {e}")
        print()

    # ------------------------------------------------------------------
    section("4. Agent with Domain-Specific Tools")
    # ------------------------------------------------------------------
    # Reset to OpenAI for final examples
    dspy.configure(lm=dspy.LM("openai/gpt-4o-mini", cache=False))

    def analyze_text(text: str) -> str:
        """Analyze a text and return word count, sentence count, and average word length."""
        words = text.split()
        sentences = text.count('.') + text.count('!') + text.count('?')
        avg_word_len = sum(len(w.strip('.,!?;:')) for w in words) / max(len(words), 1)
        return json.dumps({
            "word_count": len(words),
            "sentence_count": max(sentences, 1),
            "avg_word_length": round(avg_word_len, 2),
            "unique_words": len(set(w.lower().strip('.,!?;:') for w in words)),
        })

    def search_knowledge(query: str) -> str:
        """Search a knowledge base for facts. Returns relevant facts."""
        facts = {
            "transformer": "The Transformer architecture was introduced in 'Attention Is All You Need' (2017) by Vaswani et al. It uses self-attention mechanisms.",
            "dspy": "DSPy (Declarative Self-improving Python) was created at Stanford NLP. Published at ICLR 2024. 33,700+ GitHub stars.",
            "python": "Python was created by Guido van Rossum in 1991. It is one of the most popular programming languages.",
            "rag": "RAG (Retrieval-Augmented Generation) combines document retrieval with LLM generation to reduce hallucination.",
        }
        results = []
        for key, fact in facts.items():
            if key in query.lower():
                results.append(fact)
        return "\n".join(results) if results else "No relevant facts found."

    agent = dspy.ReAct(
        "question -> answer",
        tools=[search_knowledge, analyze_text, calculator],
    )

    question = "What is DSPy and when was it published? Also, analyze this text for me: 'The quick brown fox jumps over the lazy dog. It was a sunny day.'"
    print(f"  Question: {question}\n")
    try:
        result = agent(question=question)
        print(f"  Answer: {result.answer}")
    except Exception as e:
        print(f"  Error: {e}")

    # ------------------------------------------------------------------
    section("DEMO COMPLETE")
    # ------------------------------------------------------------------
    print("Agent capabilities demonstrated:")
    print("  - dspy.ReAct with single tool (calculator)")
    print("  - dspy.ReAct with multiple tools (4 tools)")
    print("  - Multi-provider comparison (same agent, different LMs)")
    print("  - Domain-specific tools (text analysis, knowledge search)")
    print("\nKey takeaway: Tools are plain Python functions.")
    print("No wrapper classes, no tool schemas, no decorators needed.")


if __name__ == "__main__":
    main()
