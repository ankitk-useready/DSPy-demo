"""
DSPy Demo 03: Modules and Composition
=======================================
Demonstrates:
- All core module types (Predict, ChainOfThought, ProgramOfThought)
- Custom Module composition (multi-step pipelines)
- The PyTorch-like __init__ / forward pattern
- Control flow inside forward methods

Prerequisites: pip install -U dspy
Environment:  OPENAI_API_KEY must be set
"""

import os
import sys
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


def main():
    check_api_key()
    lm = dspy.LM("openai/gpt-4o-mini", cache=False)
    dspy.configure(lm=lm)

    # ------------------------------------------------------------------
    section("1. dspy.Predict: Direct Prediction (Simplest Module)")
    # ------------------------------------------------------------------
    translate = dspy.Predict("text: str, target_language: str -> translation: str")
    result = translate(text="Hello, how are you?", target_language="French")
    print(f"Input:       Hello, how are you?")
    print(f"Target:      French")
    print(f"Translation: {result.translation}")

    # ------------------------------------------------------------------
    section("2. dspy.ChainOfThought: Reasoning Before Output")
    # ------------------------------------------------------------------
    reason_and_translate = dspy.ChainOfThought(
        "text: str, target_language: str -> translation: str"
    )
    result = reason_and_translate(
        text="The early bird catches the worm",
        target_language="Japanese"
    )
    print(f"Input:       The early bird catches the worm")
    print(f"Target:      Japanese")
    print(f"Reasoning:   {result.reasoning}")
    print(f"Translation: {result.translation}")

    # ------------------------------------------------------------------
    section("3. dspy.ProgramOfThought: Code Generation for Computation")
    # ------------------------------------------------------------------
    calculator = dspy.ProgramOfThought("question: str -> answer: float")
    try:
        result = calculator(
            question="What is the compound interest on $10,000 at 5% annual rate "
                     "compounded monthly for 3 years?"
        )
        print(f"Question: Compound interest on $10,000 at 5% for 3 years (monthly)")
        print(f"Answer:   ${result.answer:,.2f}")
    except Exception as e:
        print(f"Question: Compound interest on $10,000 at 5% for 3 years (monthly)")
        print(f"ProgramOfThought requires Deno for sandboxed code execution.")
        print(f"Skipping this section. Install Deno to enable it: https://deno.land")
        print(f"Error: {type(e).__name__}: {str(e)[:100]}")

    # ------------------------------------------------------------------
    section("4. Custom Module: Two-Step Pipeline")
    # ------------------------------------------------------------------
    class ResearchAssistant(dspy.Module):
        """Generates a research question, then provides a structured answer."""

        def __init__(self):
            self.generate_subquestions = dspy.ChainOfThought(
                "topic: str -> subquestions: list[str]"
            )
            self.answer_question = dspy.ChainOfThought(
                "question: str, context: str -> answer: str"
            )

        def forward(self, topic: str):
            # Step 1: Break the topic into sub-questions
            breakdown = self.generate_subquestions(topic=topic)
            print(f"  Sub-questions generated: {len(breakdown.subquestions)}")
            for i, sq in enumerate(breakdown.subquestions, 1):
                print(f"    {i}. {sq}")

            # Step 2: Answer each sub-question
            answers = []
            for sq in breakdown.subquestions[:3]:  # Limit to 3 for demo speed
                result = self.answer_question(
                    question=sq,
                    context=f"This is in the context of: {topic}"
                )
                answers.append(f"Q: {sq}\nA: {result.answer}")

            # Combine answers
            combined = "\n\n".join(answers)
            return dspy.Prediction(full_analysis=combined, subquestions=breakdown.subquestions)

    researcher = ResearchAssistant()
    result = researcher(topic="The impact of transformer architecture on modern NLP")
    print(f"\n  Full Analysis:\n")
    print(result.full_analysis)

    # ------------------------------------------------------------------
    section("5. Custom Module: Iterative Refinement Pattern")
    # ------------------------------------------------------------------
    class IterativeWriter(dspy.Module):
        """Writes a draft, critiques it, then produces a final version."""

        def __init__(self, max_refinements=2):
            self.max_refinements = max_refinements
            self.draft = dspy.ChainOfThought(
                "task: str, feedback: str -> text: str"
            )
            self.critique = dspy.ChainOfThought(
                "text: str, task: str -> criticism: str, score: float"
            )

        def forward(self, task: str):
            feedback = "No prior feedback. Write the first draft."
            current_text = ""

            for i in range(self.max_refinements + 1):
                # Write or revise
                result = self.draft(task=task, feedback=feedback)
                current_text = result.text

                # Critique
                critique_result = self.critique(text=current_text, task=task)
                print(f"  Iteration {i+1}: score={critique_result.score}")
                print(f"    Criticism: {critique_result.criticism[:100]}...")

                if critique_result.score >= 0.9:
                    print(f"  Converged at iteration {i+1}!")
                    break

                feedback = critique_result.criticism

            return dspy.Prediction(final_text=current_text, iterations=i+1)

    writer = IterativeWriter(max_refinements=2)
    result = writer(task="Write a compelling 2-sentence product description for a smart water bottle that tracks hydration.")
    print(f"\n  Final Text: {result.final_text}")
    print(f"  Iterations: {result.iterations}")

    # ------------------------------------------------------------------
    section("6. Custom Module: Conditional Logic (Router Pattern)")
    # ------------------------------------------------------------------
    class SmartRouter(dspy.Module):
        """Routes questions to specialized modules based on question type."""

        def __init__(self):
            self.classifier = dspy.Predict(
                "question -> question_type: Literal['factual', 'opinion', 'math', 'creative']"
            )
            self.factual = dspy.Predict("question -> answer")
            self.opinion = dspy.ChainOfThought("question -> answer")
            self.math = dspy.ProgramOfThought("question -> answer: float")
            self.creative = dspy.ChainOfThought("question -> answer")

        def forward(self, question: str):
            # Step 1: Classify the question type
            classification = self.classifier(question=question)
            qtype = classification.question_type
            print(f"  Classified as: {qtype}")

            # Step 2: Route to the appropriate specialist
            if qtype == "math":
                result = self.math(question=question)
            elif qtype == "factual":
                result = self.factual(question=question)
            elif qtype == "opinion":
                result = self.opinion(question=question)
            else:
                result = self.creative(question=question)

            return dspy.Prediction(answer=str(result.answer), question_type=qtype)

    router = SmartRouter()
    questions = [
        "What is 17 * 23 + 45?",
        "Who invented the telephone?",
        "Should I learn Rust or Go in 2026?",
        "Write a limerick about Python programming.",
    ]

    for question in questions:
        print(f"\n  Question: {question}")
        try:
            result = router(question=question)
            print(f"  Type:     {result.question_type}")
            print(f"  Answer:   {str(result.answer)[:200]}")
        except Exception as e:
            print(f"  Error:    {type(e).__name__} (ProgramOfThought requires Deno for math)")
            print(f"            Other question types still work fine.")

    # ------------------------------------------------------------------
    section("DEMO COMPLETE")
    # ------------------------------------------------------------------
    print("Module types demonstrated:")
    print("  - dspy.Predict (direct prediction)")
    print("  - dspy.ChainOfThought (reasoning before output)")
    print("  - dspy.ProgramOfThought (code generation)")
    print("  - Custom Module with sub-questions")
    print("  - Custom Module with iterative refinement")
    print("  - Custom Module with conditional routing")
    print("\nKey pattern: __init__ declares sub-modules, forward defines control flow.")


if __name__ == "__main__":
    main()
