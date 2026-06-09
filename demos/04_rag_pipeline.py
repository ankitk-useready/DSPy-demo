"""
DSPy Demo 04: RAG Pipeline with Evaluation
=============================================
Demonstrates:
- Building a RAG pipeline with DSPy
- Using dspy.Example and training data
- Defining custom metrics
- Running evaluation with dspy.evaluate.Evaluate
- Optimizing with BootstrapFewShot

Prerequisites: pip install -U dspy
Environment:  OPENAI_API_KEY must be set
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import dspy
from dspy.evaluate import Evaluate


def check_api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        sys.exit(1)


def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


# ======================================================================
# Knowledge Base (simulated retrieval for demo purposes)
# ======================================================================
KNOWLEDGE_BASE = {
    "python": [
        "Python is a high-level, interpreted programming language created by Guido van Rossum in 1991.",
        "Python emphasizes code readability with its use of significant indentation.",
        "Python supports multiple programming paradigms: procedural, object-oriented, and functional.",
        "Python's standard library is extensive, often described as 'batteries included'.",
        "Python 3.12 introduced performance improvements including faster comprehensions.",
    ],
    "dspy": [
        "DSPy is a framework for programming, not prompting, language models.",
        "DSPy was created at Stanford NLP by Omar Khattab and collaborators.",
        "DSPy was published at ICLR 2024, one of the top ML conferences.",
        "DSPy uses signatures to declare input/output behavior for LM calls.",
        "DSPy optimizers automatically tune prompts to maximize a given metric.",
        "DSPy modules like ChainOfThought and ReAct wrap signatures with prompting strategies.",
    ],
    "machine learning": [
        "Machine learning is a subset of AI that enables systems to learn from data.",
        "Supervised learning uses labeled data to train models for prediction tasks.",
        "Unsupervised learning finds patterns in data without explicit labels.",
        "Deep learning uses neural networks with many layers for representation learning.",
        "Transformers, introduced in 2017, revolutionized NLP with self-attention mechanisms.",
    ],
    "rag": [
        "RAG stands for Retrieval-Augmented Generation, combining retrieval with generation.",
        "RAG systems first retrieve relevant documents, then generate answers from them.",
        "RAG reduces hallucination by grounding generation in retrieved evidence.",
        "RAG was introduced by Lewis et al. in 2020 at Facebook AI Research.",
        "RAG pipelines typically have three stages: query, retrieve, generate.",
    ],
}


def simple_retrieve(query: str, k: int = 3) -> list[str]:
    """Simple keyword-based retrieval from our knowledge base."""
    query_lower = query.lower()
    all_passages = []
    # Score each passage by keyword overlap
    for topic, passages in KNOWLEDGE_BASE.items():
        for passage in passages:
            score = sum(1 for word in query_lower.split() if word in passage.lower())
            if topic in query_lower:
                score += 3  # Boost if topic keyword matches
            all_passages.append((score, passage))

    all_passages.sort(key=lambda x: x[0], reverse=True)
    return [p[1] for p in all_passages[:k]]


# ======================================================================
# RAG Module
# ======================================================================
class SimpleRAG(dspy.Module):
    """A simple RAG pipeline: retrieve context, then generate answer."""

    def __init__(self, k=3):
        self.k = k
        self.generate = dspy.ChainOfThought(
            "context: list[str], question: str -> answer: str"
        )

    def forward(self, question: str):
        # Retrieve relevant passages
        context = simple_retrieve(question, k=self.k)
        # Generate answer from context
        result = self.generate(context=context, question=question)
        return dspy.Prediction(
            answer=result.answer,
            reasoning=result.reasoning,
            context=context,
        )


# ======================================================================
# Training and Evaluation Data
# ======================================================================
def build_dataset():
    """Build training and evaluation datasets."""
    examples = [
        dspy.Example(
            question="Who created Python?",
            answer="Guido van Rossum"
        ),
        dspy.Example(
            question="When was Python created?",
            answer="1991"
        ),
        dspy.Example(
            question="What is DSPy?",
            answer="A framework for programming language models"
        ),
        dspy.Example(
            question="Where was DSPy published?",
            answer="ICLR 2024"
        ),
        dspy.Example(
            question="Who created DSPy?",
            answer="Omar Khattab at Stanford NLP"
        ),
        dspy.Example(
            question="What does RAG stand for?",
            answer="Retrieval-Augmented Generation"
        ),
        dspy.Example(
            question="When was RAG introduced?",
            answer="2020"
        ),
        dspy.Example(
            question="What are transformers in machine learning?",
            answer="Neural network architecture using self-attention mechanisms"
        ),
        dspy.Example(
            question="What paradigms does Python support?",
            answer="Procedural, object-oriented, and functional"
        ),
        dspy.Example(
            question="What do DSPy optimizers do?",
            answer="Automatically tune prompts to maximize a metric"
        ),
        dspy.Example(
            question="What is supervised learning?",
            answer="Learning from labeled data for prediction tasks"
        ),
        dspy.Example(
            question="How does RAG reduce hallucination?",
            answer="By grounding generation in retrieved evidence"
        ),
        dspy.Example(
            question="What is Python's standard library known for?",
            answer="Being extensive, described as batteries included"
        ),
        dspy.Example(
            question="What are DSPy signatures?",
            answer="Declarations of input/output behavior for LM calls"
        ),
        dspy.Example(
            question="What is deep learning?",
            answer="Using neural networks with many layers for representation learning"
        ),
    ]

    # Mark input fields
    examples = [ex.with_inputs("question") for ex in examples]

    # Split into train and dev
    trainset = examples[:10]
    devset = examples[10:]

    return trainset, devset


# ======================================================================
# Metrics
# ======================================================================
def answer_contains_key_info(example, pred, trace=None):
    """Check if the predicted answer contains key information from the gold answer."""
    gold_words = set(example.answer.lower().split())
    pred_lower = pred.answer.lower()

    # Count how many key words from the gold answer appear in the prediction
    matches = sum(1 for word in gold_words if word in pred_lower)
    score = matches / max(len(gold_words), 1)

    if trace is None:
        return score
    else:
        # During bootstrapping, be stricter
        return score >= 0.5


def main():
    check_api_key()
    lm = dspy.LM("openai/gpt-4o-mini", cache=False)
    dspy.configure(lm=lm)

    trainset, devset = build_dataset()

    # ------------------------------------------------------------------
    section("1. Test RAG Pipeline (Unoptimized)")
    # ------------------------------------------------------------------
    rag = SimpleRAG(k=3)

    # Test a few questions
    test_questions = [
        "Who created Python?",
        "What is DSPy used for?",
        "What does RAG stand for?",
    ]

    for q in test_questions:
        result = rag(question=q)
        print(f"  Q: {q}")
        print(f"  A: {result.answer}")
        print(f"  Context used: {len(result.context)} passages")
        print()

    # ------------------------------------------------------------------
    section("2. Evaluate Unoptimized RAG")
    # ------------------------------------------------------------------
    evaluator = Evaluate(
        devset=devset,
        num_threads=2,
        display_progress=True,
        display_table=5,
    )

    print("Running evaluation on unoptimized RAG pipeline...\n")
    baseline_result = evaluator(rag, metric=answer_contains_key_info)
    baseline_score = float(baseline_result.score)
    print(f"\nBaseline Score: {baseline_score:.1f}%")

    # ------------------------------------------------------------------
    section("3. Optimize with BootstrapFewShot")
    # ------------------------------------------------------------------
    print("Running BootstrapFewShot optimizer...\n")
    print("This finds the best few-shot demonstrations from the training set.\n")

    optimizer = dspy.BootstrapFewShot(
        metric=answer_contains_key_info,
        max_bootstrapped_demos=3,
        max_labeled_demos=3,
        max_rounds=1,
    )

    optimized_rag = optimizer.compile(rag, trainset=trainset)
    print("\nOptimization complete.")

    # ------------------------------------------------------------------
    section("4. Evaluate Optimized RAG")
    # ------------------------------------------------------------------
    print("Running evaluation on optimized RAG pipeline...\n")
    optimized_result = evaluator(optimized_rag, metric=answer_contains_key_info)
    optimized_score = float(optimized_result.score)
    print(f"\nOptimized Score: {optimized_score:.1f}%")

    # ------------------------------------------------------------------
    section("5. Compare Before and After")
    # ------------------------------------------------------------------
    print(f"  Baseline (unoptimized): {baseline_score:.1f}%")
    print(f"  Optimized:              {optimized_score:.1f}%")
    improvement = optimized_score - baseline_score
    if improvement > 0:
        print(f"  Improvement:            +{improvement:.1f}%")
    else:
        print(f"  Change:                 {improvement:.1f}%")
        print("  (Baseline was already good on this small dataset)")

    # ------------------------------------------------------------------
    section("6. Test Optimized Pipeline")
    # ------------------------------------------------------------------
    for q in test_questions:
        result = optimized_rag(question=q)
        print(f"  Q: {q}")
        print(f"  A: {result.answer}")
        print()

    # ------------------------------------------------------------------
    section("7. Save Optimized Program")
    # ------------------------------------------------------------------
    save_path = os.path.join(os.path.dirname(__file__), "optimized_rag.json")
    optimized_rag.save(save_path)
    print(f"  Saved optimized program to: {save_path}")
    print("  This JSON file contains the learned instructions and demonstrations.")
    print("  Load it in production with: program.load('optimized_rag.json')")

    # ------------------------------------------------------------------
    section("DEMO COMPLETE")
    # ------------------------------------------------------------------
    print("RAG pipeline demonstrated:")
    print("  - Custom retrieval function with knowledge base")
    print("  - dspy.ChainOfThought for answer generation")
    print("  - Custom metric (answer_contains_key_info)")
    print("  - dspy.evaluate.Evaluate for systematic evaluation")
    print("  - BootstrapFewShot optimization")
    print("  - Before/after score comparison")
    print("  - Saving optimized program to JSON")


if __name__ == "__main__":
    main()
