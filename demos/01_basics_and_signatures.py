"""
DSPy Demo 01: Basics and Signatures
====================================
Demonstrates:
- Inline and class-based signatures
- dspy.Predict and dspy.ChainOfThought modules
- Typed outputs (str, bool, list, Literal)
- Field descriptions and instructions

Prerequisites: pip install -U dspy
Environment:  OPENAI_API_KEY must be set
"""

import os
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import dspy


def check_api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        print("Set it with: $env:OPENAI_API_KEY = 'sk-...'")
        sys.exit(1)


def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def main():
    check_api_key()

    # Configure DSPy with OpenAI
    lm = dspy.LM("openai/gpt-4o-mini", cache=False)
    dspy.configure(lm=lm)

    # ------------------------------------------------------------------
    section("1. Inline Signatures with dspy.Predict")
    # ------------------------------------------------------------------
    # Simplest possible usage: one input, one output
    qa = dspy.Predict("question -> answer")
    result = qa(question="What is the capital of France?")
    print(f"Question: What is the capital of France?")
    print(f"Answer:   {result.answer}")

    # ------------------------------------------------------------------
    section("2. Inline Signatures with dspy.ChainOfThought")
    # ------------------------------------------------------------------
    # ChainOfThought automatically injects a 'reasoning' field
    cot = dspy.ChainOfThought("question -> answer")
    result = cot(question="If a train travels 60 mph for 2.5 hours, how far does it go?")
    print(f"Question:  If a train travels 60 mph for 2.5 hours, how far does it go?")
    print(f"Reasoning: {result.reasoning}")
    print(f"Answer:    {result.answer}")

    # ------------------------------------------------------------------
    section("3. Typed Output: Boolean Classification")
    # ------------------------------------------------------------------
    classify = dspy.Predict("sentence -> sentiment: bool")
    sentences = [
        "This movie was absolutely brilliant!",
        "Terrible waste of time, awful acting.",
        "The weather is nice today.",
    ]
    for sentence in sentences:
        result = classify(sentence=sentence)
        label = "Positive" if result.sentiment else "Negative"
        print(f"  [{label:8s}] {sentence}")

    # ------------------------------------------------------------------
    section("4. Typed Output: Literal (Constrained Choices)")
    # ------------------------------------------------------------------
    categorize = dspy.ChainOfThought(
        "text -> category: Literal['technology', 'science', 'politics', 'sports', 'entertainment']"
    )
    texts = [
        "Apple released the new iPhone 17 with improved AI features.",
        "Scientists discovered a new species of deep-sea fish near the Mariana Trench.",
        "The World Cup final drew over 1 billion viewers worldwide.",
    ]
    for text in texts:
        result = categorize(text=text)
        print(f"  [{result.category:15s}] {text[:65]}...")

    # ------------------------------------------------------------------
    section("5. Class-based Signature with Descriptions")
    # ------------------------------------------------------------------
    class SummarizeArticle(dspy.Signature):
        """Summarize a news article in exactly 2 sentences."""
        article: str = dspy.InputField(desc="The full text of a news article")
        summary: str = dspy.OutputField(desc="A 2-sentence summary of the article")
        key_entities: list[str] = dspy.OutputField(desc="Named entities mentioned in the article")

    summarizer = dspy.Predict(SummarizeArticle)
    article = (
        "SpaceX successfully launched its Starship rocket on its sixth test flight, "
        "reaching orbital velocity for the first time. The massive vehicle, standing "
        "400 feet tall, lifted off from Boca Chica, Texas at 7:00 AM CST. CEO Elon "
        "Musk celebrated the achievement on social media, calling it a 'giant leap "
        "for humanity.' NASA Administrator Bill Nelson congratulated the SpaceX team, "
        "noting the milestone's importance for the Artemis lunar program."
    )
    result = summarizer(article=article)
    print(f"Summary:      {result.summary}")
    print(f"Key Entities: {result.key_entities}")

    # ------------------------------------------------------------------
    section("6. Multi-field Input Signature (RAG pattern)")
    # ------------------------------------------------------------------
    rag_qa = dspy.ChainOfThought("context: list[str], question: str -> answer: str")
    result = rag_qa(
        context=[
            "The Eiffel Tower was built in 1889 for the World's Fair.",
            "It stands 330 meters tall and is located on the Champ de Mars.",
            "Gustave Eiffel's company designed and built the tower.",
        ],
        question="When was the Eiffel Tower built and who designed it?"
    )
    print(f"Reasoning: {result.reasoning}")
    print(f"Answer:    {result.answer}")

    # ------------------------------------------------------------------
    section("7. Instructions on Signatures")
    # ------------------------------------------------------------------
    toxicity_check = dspy.Predict(
        dspy.Signature(
            "comment -> toxic: bool, reason: str",
            instructions="Mark as toxic if the comment includes insults, harassment, "
                         "threats, or sarcastic derogatory remarks. Explain your reasoning.",
        )
    )
    comments = [
        "Great article, thanks for sharing!",
        "You're an absolute idiot if you believe this garbage.",
        "I respectfully disagree with the author's conclusion.",
    ]
    for comment in comments:
        result = toxicity_check(comment=comment)
        label = "TOXIC" if result.toxic else "SAFE"
        print(f"  [{label:5s}] {comment[:55]}...")
        print(f"          Reason: {result.reason}")

    # ------------------------------------------------------------------
    section("DEMO COMPLETE")
    # ------------------------------------------------------------------
    print("All signature types and module patterns demonstrated successfully.")
    print("Key takeaways:")
    print("  - Inline signatures for quick prototyping")
    print("  - Class-based signatures for production code")
    print("  - ChainOfThought auto-injects reasoning")
    print("  - Typed outputs (bool, Literal, list) parsed automatically")
    print("  - Field descriptions guide the LM")


if __name__ == "__main__":
    main()
