"""
DSPy Demo 06: Optimization Before and After
==============================================
Demonstrates:
- Full optimization pipeline with clear before/after scores
- BootstrapFewShot optimizer
- Custom metric with trace-aware behavior
- Per-example score inspection
- Saving and loading optimized programs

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
# Task: Technical Concept Explanation
# Given a technical concept, generate a clear explanation suitable for
# a non-technical audience, along with an analogy.
# ======================================================================

class ExplainConcept(dspy.Signature):
    """Explain a technical concept clearly for a non-technical audience."""
    concept: str = dspy.InputField(desc="A technical concept to explain")
    audience_level: str = dspy.InputField(desc="Target audience: 'beginner', 'intermediate', or 'expert'")
    explanation: str = dspy.OutputField(desc="A clear, accessible explanation of the concept")
    analogy: str = dspy.OutputField(desc="A real-world analogy that makes the concept intuitive")
    key_takeaway: str = dspy.OutputField(desc="One sentence summarizing the most important point")


class ConceptExplainer(dspy.Module):
    def __init__(self):
        self.explain = dspy.ChainOfThought(ExplainConcept)

    def forward(self, concept: str, audience_level: str = "beginner"):
        return self.explain(concept=concept, audience_level=audience_level)


# ======================================================================
# Dataset
# ======================================================================
def build_dataset():
    examples = [
        dspy.Example(
            concept="API (Application Programming Interface)",
            audience_level="beginner",
            explanation="An API is like a menu at a restaurant. It shows you what you can order without needing to know how the kitchen works.",
            analogy="A restaurant menu",
            key_takeaway="APIs let different software systems talk to each other through a defined set of requests and responses.",
        ),
        dspy.Example(
            concept="Machine Learning",
            audience_level="beginner",
            explanation="Machine learning is when computers learn patterns from examples instead of being explicitly programmed.",
            analogy="Teaching a child to recognize cats by showing many cat photos",
            key_takeaway="ML systems improve through experience with data rather than through manual programming.",
        ),
        dspy.Example(
            concept="Encryption",
            audience_level="beginner",
            explanation="Encryption scrambles your data into unreadable code that can only be unscrambled with the right key.",
            analogy="A lockbox where only you have the key",
            key_takeaway="Encryption protects data by making it unreadable to anyone without the decryption key.",
        ),
        dspy.Example(
            concept="Docker Container",
            audience_level="intermediate",
            explanation="A Docker container packages an application with all its dependencies into a standardized unit.",
            analogy="A shipping container that works on any ship, truck, or train",
            key_takeaway="Containers ensure your application runs the same way everywhere by bundling code with its environment.",
        ),
        dspy.Example(
            concept="Neural Network",
            audience_level="beginner",
            explanation="A neural network is a computing system inspired by the brain, made of layers of connected nodes.",
            analogy="An assembly line where each station refines the product",
            key_takeaway="Neural networks learn to recognize patterns by passing data through layers of processing.",
        ),
        dspy.Example(
            concept="Version Control (Git)",
            audience_level="beginner",
            explanation="Version control tracks every change to your code so you can go back in time if something breaks.",
            analogy="Track changes in a Word document, but for code",
            key_takeaway="Git lets teams collaborate on code without overwriting each other's work.",
        ),
        dspy.Example(
            concept="Cloud Computing",
            audience_level="beginner",
            explanation="Cloud computing lets you use powerful computers over the internet instead of buying your own.",
            analogy="Renting a car instead of buying one",
            key_takeaway="Cloud computing provides on-demand access to computing resources without upfront hardware investment.",
        ),
        dspy.Example(
            concept="Recursion",
            audience_level="intermediate",
            explanation="Recursion is when a function calls itself to break a big problem into smaller identical sub-problems.",
            analogy="Russian nesting dolls, each containing a smaller version of itself",
            key_takeaway="Recursion solves complex problems by repeatedly applying the same logic to progressively simpler cases.",
        ),
        dspy.Example(
            concept="Load Balancer",
            audience_level="intermediate",
            explanation="A load balancer distributes incoming traffic across multiple servers to prevent any single server from being overwhelmed.",
            analogy="A receptionist directing patients to different doctors based on who is least busy",
            key_takeaway="Load balancers improve reliability and performance by spreading work across multiple servers.",
        ),
        dspy.Example(
            concept="Blockchain",
            audience_level="beginner",
            explanation="A blockchain is a shared digital ledger where records are linked together and secured by cryptography.",
            analogy="A public notebook where every entry is permanent and verified by everyone",
            key_takeaway="Blockchain creates a tamper-proof record of transactions without needing a central authority.",
        ),
        dspy.Example(
            concept="Microservices",
            audience_level="intermediate",
            explanation="Microservices break a large application into small, independent services that each handle one specific task.",
            analogy="A food court where each stall specializes in one cuisine instead of one restaurant doing everything",
            key_takeaway="Microservices allow teams to develop, deploy, and scale individual features independently.",
        ),
        dspy.Example(
            concept="DNS (Domain Name System)",
            audience_level="beginner",
            explanation="DNS translates human-readable website names into the IP addresses that computers use.",
            analogy="A phone book that converts names to phone numbers",
            key_takeaway="DNS is the internet's address book, turning domain names into machine-readable IP addresses.",
        ),
    ]

    examples = [ex.with_inputs("concept", "audience_level") for ex in examples]
    trainset = examples[:8]
    devset = examples[8:]
    return trainset, devset


# ======================================================================
# Metric
# ======================================================================
def explanation_quality(example, pred, trace=None):
    """Score the quality of the explanation on multiple dimensions."""
    score = 0.0
    max_score = 4.0

    # 1. Does the explanation exist and have reasonable length?
    if hasattr(pred, 'explanation') and pred.explanation and len(pred.explanation) > 20:
        score += 1.0

    # 2. Does the analogy exist and differ from the explanation?
    if hasattr(pred, 'analogy') and pred.analogy and len(pred.analogy) > 5:
        if pred.analogy.lower() not in pred.explanation.lower():
            score += 1.0

    # 3. Does the key takeaway exist and is it concise (under 200 chars)?
    if hasattr(pred, 'key_takeaway') and pred.key_takeaway:
        if len(pred.key_takeaway) < 200:
            score += 1.0

    # 4. Does the explanation mention or relate to the concept?
    if hasattr(pred, 'explanation') and pred.explanation:
        concept_words = set(example.concept.lower().split())
        explanation_lower = pred.explanation.lower()
        if any(w in explanation_lower for w in concept_words if len(w) > 3):
            score += 1.0

    normalized = score / max_score

    if trace is not None:
        # During bootstrapping, require at least 3 out of 4 criteria
        return normalized >= 0.75
    return normalized


def main():
    check_api_key()
    lm = dspy.LM("openai/gpt-4o-mini", cache=False)
    dspy.configure(lm=lm)

    trainset, devset = build_dataset()

    print(f"Training set:   {len(trainset)} examples")
    print(f"Evaluation set: {len(devset)} examples")

    # ------------------------------------------------------------------
    section("1. Baseline Evaluation (Before Optimization)")
    # ------------------------------------------------------------------
    program = ConceptExplainer()

    evaluator = Evaluate(
        devset=devset,
        num_threads=2,
        display_progress=True,
        display_table=0,
    )

    print("Evaluating unoptimized program...\n")
    baseline_result = evaluator(program, metric=explanation_quality)
    baseline_score = float(baseline_result.score)
    print(f"\n  BASELINE SCORE: {baseline_score:.1f}%")

    # Show individual predictions
    print("\n  Sample predictions (before optimization):")
    for ex in devset[:2]:
        pred = program(concept=ex.concept, audience_level=ex.audience_level)
        print(f"\n  Concept: {ex.concept}")
        print(f"  Explanation: {pred.explanation[:150]}...")
        print(f"  Analogy: {pred.analogy}")
        print(f"  Key Takeaway: {pred.key_takeaway}")

    # ------------------------------------------------------------------
    section("2. Optimization with BootstrapFewShot")
    # ------------------------------------------------------------------
    print("Running BootstrapFewShot optimizer...")
    print("This will:")
    print("  1. Run the program on training examples")
    print("  2. Keep high-scoring outputs as demonstrations")
    print("  3. Include those demonstrations in the prompt")
    print()

    optimizer = dspy.BootstrapFewShot(
        metric=explanation_quality,
        max_bootstrapped_demos=4,
        max_labeled_demos=4,
        max_rounds=1,
    )

    optimized_program = optimizer.compile(program, trainset=trainset)
    print("\nOptimization complete.")

    # ------------------------------------------------------------------
    section("3. Optimized Evaluation (After Optimization)")
    # ------------------------------------------------------------------
    print("Evaluating optimized program...\n")
    optimized_result = evaluator(optimized_program, metric=explanation_quality)
    optimized_score = float(optimized_result.score)
    print(f"\n  OPTIMIZED SCORE: {optimized_score:.1f}%")

    # Show individual predictions
    print("\n  Sample predictions (after optimization):")
    for ex in devset[:2]:
        pred = optimized_program(concept=ex.concept, audience_level=ex.audience_level)
        print(f"\n  Concept: {ex.concept}")
        print(f"  Explanation: {pred.explanation[:150]}...")
        print(f"  Analogy: {pred.analogy}")
        print(f"  Key Takeaway: {pred.key_takeaway}")

    # ------------------------------------------------------------------
    section("4. Results Comparison")
    # ------------------------------------------------------------------
    print(f"  {'Metric':<30} {'Before':>10} {'After':>10} {'Change':>10}")
    print(f"  {'-'*30} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'Explanation Quality':<30} {baseline_score:>9.1f}% {optimized_score:>9.1f}% {optimized_score - baseline_score:>+9.1f}%")

    if optimized_score > baseline_score:
        print(f"\n  The optimizer improved performance by {optimized_score - baseline_score:.1f} percentage points.")
        print("  It did this by finding better few-shot demonstrations from the training data.")
    elif optimized_score == baseline_score:
        print(f"\n  Scores are identical. The baseline was already strong on this small dev set.")
        print("  With a larger dataset, optimization typically shows clear gains.")
    else:
        print(f"\n  Score decreased slightly. This can happen with small datasets.")
        print("  With more training data and larger dev sets, optimization reliably improves.")

    # ------------------------------------------------------------------
    section("5. Save Optimized Program")
    # ------------------------------------------------------------------
    save_path = os.path.join(os.path.dirname(__file__), "optimized_explainer.json")
    optimized_program.save(save_path)
    print(f"  Saved to: {save_path}")
    print(f"  This JSON contains the learned demonstrations and can be loaded for production use.")

    # ------------------------------------------------------------------
    section("6. Load and Verify")
    # ------------------------------------------------------------------
    fresh_program = ConceptExplainer()
    fresh_program.load(save_path)

    # Test the loaded program
    test_result = fresh_program(
        concept="Kubernetes",
        audience_level="beginner"
    )
    print(f"  Loaded program test:")
    print(f"  Concept:     Kubernetes")
    print(f"  Explanation: {test_result.explanation[:150]}...")
    print(f"  Analogy:     {test_result.analogy}")
    print(f"  Takeaway:    {test_result.key_takeaway}")

    # ------------------------------------------------------------------
    section("DEMO COMPLETE")
    # ------------------------------------------------------------------
    print("Full optimization pipeline demonstrated:")
    print(f"  1. Baseline evaluation:     {baseline_score:.1f}%")
    print(f"  2. BootstrapFewShot optimization")
    print(f"  3. Post-optimization eval:  {optimized_score:.1f}%")
    print(f"  4. Saved optimized program to JSON")
    print(f"  5. Loaded and verified the saved program")
    print()
    print("Key insight: The optimizer found better prompts automatically.")
    print("No manual prompt engineering was needed.")


if __name__ == "__main__":
    main()
