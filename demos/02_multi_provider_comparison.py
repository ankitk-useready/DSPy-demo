"""
DSPy Demo 02: Multi-Provider Comparison
=========================================
Demonstrates:
- The SAME DSPy program running across OpenAI, Anthropic, and Gemini
- Zero code changes between providers
- Comparing output quality, style, and latency
- Usage tracking per provider

Prerequisites: pip install -U dspy
Environment:  OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY must be set
"""

import os
import sys
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import dspy


def check_api_keys():
    keys = {
        "OPENAI_API_KEY": "OpenAI",
        "ANTHROPIC_API_KEY": "Anthropic",
        "GOOGLE_API_KEY": "Google Gemini",
        "GEMINI_API_KEY": "Google Gemini",
    }
    missing = []
    available = {}
    for env_var, name in keys.items():
        if os.environ.get(env_var):
            available[env_var] = name
        else:
            missing.append(f"  {env_var} ({name})")

    if not available:
        print("ERROR: No API keys found. Set at least one of:")
        for m in missing:
            print(m)
        sys.exit(1)

    if missing:
        print("WARNING: Some API keys are missing (those providers will be skipped):")
        for m in missing:
            print(m)
        print()

    return available


def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def get_providers(available_keys: dict) -> dict:
    """Build provider dict based on available API keys.
    Returns dict of {display_name: (model_string, extra_kwargs)}
    """
    providers = {}
    if "OPENAI_API_KEY" in available_keys:
        providers["OpenAI GPT-4o-mini"] = ("openai/gpt-4o-mini", {})
    if "ANTHROPIC_API_KEY" in available_keys:
        providers["Anthropic Claude Sonnet"] = ("anthropic/claude-sonnet-4-20250514", {})
    if "GOOGLE_API_KEY" in available_keys or "GEMINI_API_KEY" in available_keys:
        gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        providers["Google Gemini Flash"] = ("gemini/gemini-2.5-flash", {"api_key": gemini_key})
    return providers


def main():
    available_keys = check_api_keys()
    providers = get_providers(available_keys)

    # ==================================================================
    section("TEST 1: Simple Question Answering")
    # ==================================================================
    # The SAME program, zero code changes between providers
    qa_program = dspy.ChainOfThought("question -> answer")
    question = "Explain the difference between TCP and UDP in exactly 3 sentences."

    print(f"Question: {question}\n")

    for name, (model_string, extra_kwargs) in providers.items():
        try:
            dspy.configure(lm=dspy.LM(model_string, cache=False, num_retries=1, **extra_kwargs))
            start = time.time()
            result = qa_program(question=question)
            elapsed = time.time() - start

            print(f"--- {name} ({elapsed:.2f}s) ---")
            print(f"Answer: {result.answer}")
        except Exception as e:
            elapsed = time.time() - start
            print(f"--- {name} ({elapsed:.2f}s) ---")
            print(f"Error: {e}")
        print()

    # ==================================================================
    section("TEST 2: Structured Output (Classification)")
    # ==================================================================
    class ClassifyEmail(dspy.Signature):
        """Classify an email into a category and extract action items."""
        email_text: str = dspy.InputField(desc="The full email text")
        category: Literal['urgent', 'informational', 'action_required', 'spam'] = dspy.OutputField()
        summary: str = dspy.OutputField(desc="One-sentence summary")
        action_items: list[str] = dspy.OutputField(desc="List of action items, empty if none")

    classifier = dspy.Predict(ClassifyEmail)
    email = (
        "Hi Team,\n\n"
        "The production server is showing 502 errors since 3 AM. "
        "Current error rate is 15% and rising. We need someone to:\n"
        "1. Check the nginx logs immediately\n"
        "2. Restart the API gateway if needed\n"
        "3. Notify the on-call engineer\n\n"
        "This is blocking all customer signups.\n\n"
        "Best, DevOps Bot"
    )

    print(f"Email:\n{email}\n")

    for name, (model_string, extra_kwargs) in providers.items():
        try:
            dspy.configure(lm=dspy.LM(model_string, cache=False, num_retries=1, **extra_kwargs))
            start = time.time()
            result = classifier(email_text=email)
            elapsed = time.time() - start

            print(f"--- {name} ({elapsed:.2f}s) ---")
            print(f"  Category:     {result.category}")
            print(f"  Summary:      {result.summary}")
            print(f"  Action Items: {result.action_items}")
        except Exception as e:
            elapsed = time.time() - start
            print(f"--- {name} ({elapsed:.2f}s) ---")
            print(f"  Error: {e}")
        print()

    # ==================================================================
    section("TEST 3: Creative Generation with Constraints")
    # ==================================================================
    class WriteHaiku(dspy.Signature):
        """Write a haiku (5-7-5 syllable poem) about the given topic."""
        topic: str = dspy.InputField()
        haiku: str = dspy.OutputField(desc="A haiku poem with 3 lines in 5-7-5 syllable format")
        explanation: str = dspy.OutputField(desc="Brief explanation of imagery used")

    poet = dspy.Predict(WriteHaiku)
    topics = ["artificial intelligence", "a rainy morning", "the ocean at night"]

    for topic in topics:
        print(f"\nTopic: '{topic}'")
        print("-" * 50)
        for name, (model_string, extra_kwargs) in providers.items():
            try:
                dspy.configure(lm=dspy.LM(model_string, cache=False, num_retries=1, **extra_kwargs))
                result = poet(topic=topic)
                print(f"  {name}:")
                print(f"    {result.haiku}")
                print(f"    (Imagery: {result.explanation})")
            except Exception as e:
                print(f"  {name}: Error - {e}")
        print()

    # ==================================================================
    section("TEST 4: Complex Reasoning (Chain-of-Thought Comparison)")
    # ==================================================================
    cot = dspy.ChainOfThought("problem: str -> solution: str, final_answer: float")

    problem = (
        "A store sells apples at $1.50 each and oranges at $2.00 each. "
        "Sarah buys 4 apples and 3 oranges. She has a 10% discount coupon. "
        "She pays with a $20 bill. How much change does she receive?"
    )

    print(f"Problem: {problem}\n")

    for name, (model_string, extra_kwargs) in providers.items():
        try:
            dspy.configure(lm=dspy.LM(model_string, cache=False, num_retries=1, **extra_kwargs))
            start = time.time()
            result = cot(problem=problem)
            elapsed = time.time() - start

            print(f"--- {name} ({elapsed:.2f}s) ---")
            print(f"  Reasoning: {result.solution[:200]}...")
            print(f"  Answer:    ${result.final_answer}")
        except Exception as e:
            elapsed = time.time() - start
            print(f"--- {name} ({elapsed:.2f}s) ---")
            print(f"  Error: {e}")
        print()

    correct_answer = 20.0 - (4 * 1.50 + 3 * 2.00) * 0.90
    print(f"  Correct answer: ${correct_answer:.2f}")

    # ==================================================================
    section("TEST 5: Multi-step Pipeline (Same Code, All Providers)")
    # ==================================================================
    class AnalyzeAndRespond(dspy.Module):
        """A two-step pipeline: analyze sentiment, then craft a response."""
        def __init__(self):
            self.analyze = dspy.ChainOfThought(
                "customer_message -> sentiment: Literal['positive', 'negative', 'neutral'], "
                "key_issues: list[str]"
            )
            self.respond = dspy.ChainOfThought(
                "customer_message, sentiment, key_issues: list[str] -> response: str"
            )

        def forward(self, customer_message: str):
            analysis = self.analyze(customer_message=customer_message)
            return self.respond(
                customer_message=customer_message,
                sentiment=analysis.sentiment,
                key_issues=analysis.key_issues,
            )

    pipeline = AnalyzeAndRespond()
    customer_msg = (
        "I ordered a laptop 2 weeks ago and it still has not arrived. "
        "The tracking shows it has been sitting in a warehouse for 5 days. "
        "This is my third time contacting support. Very frustrated."
    )

    print(f"Customer Message:\n{customer_msg}\n")

    for name, (model_string, extra_kwargs) in providers.items():
        try:
            dspy.configure(lm=dspy.LM(model_string, cache=False, num_retries=1, **extra_kwargs))
            start = time.time()
            result = pipeline(customer_message=customer_msg)
            elapsed = time.time() - start

            print(f"--- {name} ({elapsed:.2f}s) ---")
            print(f"  Response: {result.response}")
        except Exception as e:
            elapsed = time.time() - start
            print(f"--- {name} ({elapsed:.2f}s) ---")
            print(f"  Error: {e}")
        print()

    # ==================================================================
    section("COMPARISON COMPLETE")
    # ==================================================================
    print(f"Ran {len(providers)} providers across 5 different tasks.")
    print("Key observation: ZERO code changes between providers.")
    print("Only the dspy.LM() configuration string changed.")
    print("\nProviders tested:")
    for name, (model, _) in providers.items():
        print(f"  - {name} ({model})")


if __name__ == "__main__":
    main()
