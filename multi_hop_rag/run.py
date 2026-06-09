#!/usr/bin/env python3
"""
══════════════════════════════════════════════════════════════════════════
  SELF-IMPROVING MULTI-HOP RAG WITH AUTOMATIC GEPA OPTIMIZATION
══════════════════════════════════════════════════════════════════════════

This script demonstrates a complete, end-to-end multi-hop RAG pipeline
that **automatically improves itself** using the GEPA optimisation cycle:

    G — GENERATE  : Run the baseline pipeline to collect prediction traces
    E — EVALUATE  : Score every trace with a composite multi-hop metric
    P — PROPOSE   : Use DSPy BootstrapFewShot to propose better prompts
    A — APPLY     : Deploy the optimised pipeline and validate improvement

Pipeline architecture (each question goes through three stages):
    1. Query Decomposition  — break a complex question into sub-questions
    2. Multi-Hop Retrieval  — retrieve passages for each sub-question
    3. Evidence Synthesis   — reason across passages to produce a final answer

Providers: Uses models specified via .env (OPENAI_MODEL, ANTHROPIC_MODEL,
           GEMINI_MODEL) with automatic fallback to proven defaults.

Usage:
    python multi_hop_rag/run.py
"""

import os
import sys
import time
from pathlib import Path

# ── Resolve paths so imports work from any working directory ──────────
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent

sys.path.insert(0, str(_THIS_DIR))

from dotenv import load_dotenv
load_dotenv(_PROJECT_ROOT / ".env")

import dspy
from dspy.evaluate import Evaluate

# Local modules
from knowledge_base import (
    PASSAGES, retrieve, multi_hop_retrieve, retrieve_with_scores,
    get_passage_count, get_domain_counts,
)
from pipeline import MultiHopRAG
from dataset import build_dataset, multi_hop_metric, score_breakdown


# ══════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════

def banner(title: str, char: str = "═") -> None:
    width = 70
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}\n")


def sub_banner(title: str) -> None:
    width = 70
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}\n")


def _try_create_lm(model_string: str, **kwargs) -> dspy.LM | None:
    """Try to create a dspy.LM; return None on failure."""
    try:
        lm = dspy.LM(model_string, cache=False, num_retries=1, **kwargs)
        # Quick smoke test — send a trivial request
        dspy.configure(lm=lm)
        dspy.Predict("q -> a")(q="ping")
        return lm
    except Exception:
        return None


def get_primary_lm() -> tuple[dspy.LM, str]:
    """
    Return the best available LM, preferring the .env MODEL overrides
    and falling back to proven defaults.
    """
    openai_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    anthropic_model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    # Try OpenAI override first (most reliable)
    if os.environ.get("OPENAI_API_KEY"):
        lm = _try_create_lm(f"openai/{openai_model}")
        if lm:
            return lm, f"openai/{openai_model}"
        # Fallback
        lm = _try_create_lm("openai/gpt-4o-mini")
        if lm:
            return lm, "openai/gpt-4o-mini"

    # Try Anthropic
    if os.environ.get("ANTHROPIC_API_KEY"):
        lm = _try_create_lm(f"anthropic/{anthropic_model}")
        if lm:
            return lm, f"anthropic/{anthropic_model}"
        lm = _try_create_lm("anthropic/claude-sonnet-4-20250514")
        if lm:
            return lm, "anthropic/claude-sonnet-4-20250514"

    # Try Gemini
    if gemini_key:
        lm = _try_create_lm(f"gemini/{gemini_model}", api_key=gemini_key)
        if lm:
            return lm, f"gemini/{gemini_model}"
        lm = _try_create_lm("gemini/gemini-2.5-flash", api_key=gemini_key)
        if lm:
            return lm, "gemini/gemini-2.5-flash"

    print("ERROR: No working LM provider found. Check API keys in .env")
    sys.exit(1)


def get_all_providers() -> dict[str, tuple[str, dict]]:
    """
    Return a dict  { display_name: (model_string, extra_kwargs) }
    for every provider whose API key is present, using .env overrides.
    """
    providers: dict[str, tuple[str, dict]] = {}
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    if os.environ.get("OPENAI_API_KEY"):
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        providers[f"OpenAI ({model})"] = (f"openai/{model}", {})

    if os.environ.get("ANTHROPIC_API_KEY"):
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
        providers[f"Anthropic ({model})"] = (f"anthropic/{model}", {})

    if gemini_key:
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        providers[f"Gemini ({model})"] = (
            f"gemini/{model}",
            {"api_key": gemini_key},
        )

    return providers


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════

def main() -> None:

    overall_start = time.time()
    banner("SELF-IMPROVING MULTI-HOP RAG WITH AUTOMATIC GEPA OPTIMIZATION")

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 0 — CONFIGURATION & SETUP
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 0: CONFIGURATION & SETUP")

    print("  API Keys:")
    for name, env_var in [
        ("OpenAI", "OPENAI_API_KEY"),
        ("Anthropic", "ANTHROPIC_API_KEY"),
        ("Gemini", "GEMINI_API_KEY"),
    ]:
        status = "configured" if os.environ.get(env_var) else "NOT SET"
        symbol = "+" if os.environ.get(env_var) else "-"
        print(f"    [{symbol}] {name:<12} {status}")

    print("\n  Model Overrides (from .env):")
    print(f"    OPENAI_MODEL:    {os.environ.get('OPENAI_MODEL', '(default)')}")
    print(f"    ANTHROPIC_MODEL: {os.environ.get('ANTHROPIC_MODEL', '(default)')}")
    print(f"    GEMINI_MODEL:    {os.environ.get('GEMINI_MODEL', '(default)')}")

    # Select primary LM
    print("\n  Selecting primary LM (with automatic fallback)...")
    primary_lm, primary_name = get_primary_lm()
    dspy.configure(lm=primary_lm)
    print(f"  Primary LM: {primary_name}")

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 1 — KNOWLEDGE BASE OVERVIEW
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 1: KNOWLEDGE BASE OVERVIEW")

    total = get_passage_count()
    domains = get_domain_counts()
    print(f"  Total passages: {total}")
    print(f"  Domains:")
    for domain, count in domains.items():
        print(f"    - {domain}: {count} passages")

    print("\n  Sample retrieval test:")
    print('  Query: "Who created ImageNet and where do they work?"')
    results = retrieve("Who created ImageNet and where do they work?", k=3)
    for i, r in enumerate(results, 1):
        print(f"    {i}. {r[:120]}...")

    print('\n  Query: "What company acquired DeepMind?"')
    results = retrieve("What company acquired DeepMind?", k=3)
    for i, r in enumerate(results, 1):
        print(f"    {i}. {r[:120]}...")

    # Retrieval quality analysis with BM25 scores
    print("\n  Retrieval Quality Analysis (BM25 scores):")
    test_queries = [
        "Who invented GANs?",
        "What year was the Transformer paper published?",
        "Where is DeepMind located?",
    ]
    for tq in test_queries:
        scored_results = retrieve_with_scores(tq, k=3)
        print(f'    "{tq}"')
        for text, score, pid in scored_results:
            print(f"      [{pid}] score={score:.2f}  {text[:80]}...")
        print()

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 2 — BASELINE MULTI-HOP RAG DEMONSTRATION
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 2: BASELINE MULTI-HOP RAG DEMONSTRATION")

    trainset, devset = build_dataset()
    print(f"  Dataset: {len(trainset)} training / {len(devset)} development examples")
    print(f"  Every question requires 2-3 hops of reasoning.\n")

    rag = MultiHopRAG(k_per_hop=3)

    # Demonstrate on 3 sample questions
    sample_questions = [
        trainset[0],   # At which university did the creator of ImageNet work?
        trainset[3],   # What company acquired the organization that created AlphaGo?
        trainset[6],   # What tech company co-founded by a PhD student of Hinton launched ChatGPT?
    ]

    for ex in sample_questions:
        print(f"  Q: {ex.question}")
        start = time.time()
        pred = rag(question=ex.question)
        elapsed = time.time() - start
        print(f"  Sub-questions: {pred.sub_questions}")
        print(f"  Passages retrieved: {len(pred.context)}")
        print(f"  Reasoning: {pred.reasoning[:200]}...")
        print(f"  Answer:   {pred.answer}")
        print(f"  Confidence: {getattr(pred, 'confidence', 'N/A')}  |  Verified: {getattr(pred, 'verification_status', 'N/A')}")
        print(f"  Expected: {ex.answer}")
        print(f"  Time: {elapsed:.2f}s")
        breakdown = score_breakdown(ex, pred)
        print(f"  Scores: {', '.join(f'{k}={v:.2f}' for k, v in breakdown.items())}")
        print()

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 3 — BASELINE EVALUATION (FORMAL)
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 3: BASELINE EVALUATION")

    evaluator = Evaluate(
        devset=devset,
        num_threads=2,
        display_progress=True,
        display_table=0,
    )

    print("  Evaluating unoptimised multi-hop RAG on development set...\n")
    baseline_result = evaluator(rag, metric=multi_hop_metric)
    baseline_score = float(baseline_result.score)
    print(f"\n  BASELINE SCORE: {baseline_score:.1f}%")

    # Per-example breakdown
    print("\n  Per-example breakdown (dev set):")
    for ex in devset:
        pred = rag(question=ex.question)
        bd = score_breakdown(ex, pred)
        composite = sum(bd.values()) / len(bd)
        status = "PASS" if composite >= 0.5 else "FAIL"
        print(f"    [{status}] {ex.question[:70]}...")
        print(f"          Predicted: {pred.answer}  |  Gold: {ex.answer}")
        print(f"          Scores: {', '.join(f'{k}={v:.2f}' for k, v in bd.items())}")

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 4 — GEPA OPTIMIZATION CYCLE
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 4: GEPA OPTIMIZATION CYCLE")

    print("  GEPA = Generate → Evaluate → Propose → Apply")
    print("  The pipeline automatically improves itself through this cycle.\n")

    # ── 4a: GENERATE ──────────────────────────────────────────────
    sub_banner("PHASE 4a: GENERATE — Collecting Baseline Traces")

    print(f"  Running multi-hop RAG pipeline on {len(trainset)} training examples...")
    train_predictions: list[tuple[dspy.Example, dspy.Prediction]] = []
    for i, ex in enumerate(trainset, 1):
        pred = rag(question=ex.question)
        train_predictions.append((ex, pred))
        if i % 5 == 0 or i == len(trainset):
            print(f"    Processed {i}/{len(trainset)} examples")

    print(f"  Collected {len(train_predictions)} prediction traces.")

    # ── 4b: EVALUATE ──────────────────────────────────────────────
    sub_banner("PHASE 4b: EVALUATE — Scoring with Composite Metrics")

    dim_totals: dict[str, float] = {}
    all_composites: list[float] = []

    for ex, pred in train_predictions:
        bd = score_breakdown(ex, pred)
        composite = sum(bd.values()) / len(bd)
        all_composites.append(composite)
        for dim, val in bd.items():
            dim_totals[dim] = dim_totals.get(dim, 0.0) + val

    n = len(train_predictions)
    print("  Training-set metric breakdown (averages):")
    print(f"    {'Dimension':<20} {'Average':>8}")
    print(f"    {'─' * 20} {'─' * 8}")
    for dim in ["correctness", "reasoning", "multi_hop", "completeness"]:
        avg = dim_totals.get(dim, 0) / n
        print(f"    {dim:<20} {avg:>8.3f}")
    composite_avg = sum(all_composites) / n
    print(f"    {'─' * 20} {'─' * 8}")
    print(f"    {'COMPOSITE':<20} {composite_avg:>8.3f}")

    # Identify best and worst
    scored_pairs = sorted(
        zip(all_composites, train_predictions), key=lambda x: x[0]
    )
    print("\n  Top-performing training examples:")
    for score, (ex, pred) in scored_pairs[-3:]:
        print(f"    [{score:.2f}] {ex.question[:65]}...")
        print(f"           → {pred.answer}")
    print("\n  Lowest-performing training examples:")
    for score, (ex, pred) in scored_pairs[:3]:
        print(f"    [{score:.2f}] {ex.question[:65]}...")
        print(f"           → {pred.answer}")

    # ── 4c: PROPOSE ───────────────────────────────────────────────
    sub_banner("PHASE 4c: PROPOSE — Optimising with BootstrapFewShot")

    print("  Optimizer: dspy.BootstrapFewShot")
    print("    max_bootstrapped_demos : 4")
    print("    max_labeled_demos      : 4")
    print("    max_rounds             : 2")
    print()
    print("  The optimizer will:")
    print("    1. Run the pipeline on training examples")
    print("    2. Score each trace with multi_hop_metric")
    print("    3. Select the highest-scoring traces as few-shot demonstrations")
    print("    4. Insert demonstrations into the prompt for each sub-module")
    print()

    # Create a fresh pipeline for optimisation
    rag_for_opt = MultiHopRAG(k_per_hop=3)

    optimizer = dspy.BootstrapFewShot(
        metric=multi_hop_metric,
        max_bootstrapped_demos=4,
        max_labeled_demos=4,
        max_rounds=2,
    )

    print("  Running optimisation...\n")
    try:
        optimised_rag = optimizer.compile(rag_for_opt, trainset=trainset)
        print("\n  Optimisation complete — demonstrations selected and inserted.")
    except Exception as e:
        print(f"\n  WARNING: Optimisation encountered an error ({type(e).__name__}: {e})")
        print("  Falling back to unoptimised pipeline for remaining phases.")
        optimised_rag = rag_for_opt

    # ── 4d: APPLY ─────────────────────────────────────────────────
    sub_banner("PHASE 4d: APPLY — Deploying Optimised Pipeline")

    print("  Testing optimised pipeline on sample questions...\n")
    for ex in sample_questions:
        pred = optimised_rag(question=ex.question)
        match = "PASS" if ex.answer.lower() in pred.answer.lower() else "CHECK"
        print(f"  Q: {ex.question}")
        print(f"  A: {pred.answer}")
        print(f"  Confidence: {getattr(pred, 'confidence', 'N/A')}  |  Verified: {getattr(pred, 'verification_status', 'N/A')}")
        print(f"  Expected: {ex.answer}  [{match}]")
        print()

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 5 — OPTIMISED EVALUATION
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 5: OPTIMISED EVALUATION")

    print("  Evaluating optimised multi-hop RAG on development set...\n")
    optimised_result = evaluator(optimised_rag, metric=multi_hop_metric)
    optimised_score = float(optimised_result.score)
    print(f"\n  OPTIMISED SCORE: {optimised_score:.1f}%")

    # Per-example breakdown with confidence analysis
    print("\n  Per-example breakdown (dev set):")
    confidence_counts: dict[str, int] = {}
    verification_counts: dict[str, int] = {}
    for ex in devset:
        pred = optimised_rag(question=ex.question)
        bd = score_breakdown(ex, pred)
        composite = sum(bd.values()) / len(bd)
        status = "PASS" if composite >= 0.5 else "FAIL"
        conf = getattr(pred, "confidence", "N/A")
        vstatus = getattr(pred, "verification_status", "N/A")
        confidence_counts[conf] = confidence_counts.get(conf, 0) + 1
        verification_counts[vstatus] = verification_counts.get(vstatus, 0) + 1
        print(f"    [{status}] {ex.question[:70]}...")
        print(f"          Predicted: {pred.answer}  |  Gold: {ex.answer}")
        print(f"          Confidence: {conf}  |  Verified: {vstatus}")
        print(f"          Scores: {', '.join(f'{k}={v:.2f}' for k, v in bd.items())}")

    print("\n  Confidence distribution:")
    for c, n in sorted(confidence_counts.items()):
        print(f"    {c}: {n}/{len(devset)}")
    print("  Verification distribution:")
    for v, n in sorted(verification_counts.items()):
        print(f"    {v}: {n}/{len(devset)}")

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 6 — BEFORE / AFTER COMPARISON
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 6: BEFORE / AFTER COMPARISON")

    print(f"  {'Metric':<35} {'Before':>10} {'After':>10} {'Change':>10}")
    print(f"  {'─' * 35} {'─' * 10} {'─' * 10} {'─' * 10}")
    print(
        f"  {'Multi-Hop RAG Quality':<35} "
        f"{baseline_score:>9.1f}% {optimised_score:>9.1f}% "
        f"{optimised_score - baseline_score:>+9.1f}%"
    )

    improvement = optimised_score - baseline_score
    if improvement > 0:
        print(f"\n  The GEPA optimizer improved performance by {improvement:.1f} percentage points.")
        print("  It found better few-shot demonstrations that guide the LM to")
        print("  produce higher-quality multi-hop reasoning and more accurate answers.")
    elif improvement == 0:
        print(f"\n  Scores are identical — the baseline was already strong on this dev set.")
        print("  With a larger dataset or more complex questions, GEPA typically yields clear gains.")
    else:
        print(f"\n  Score decreased slightly ({improvement:+.1f}%). This can occur with small dev sets")
        print("  due to variance. Re-running optimisation or using more training data helps.")

    # Self-improvement demo: show same question before and after
    sub_banner("Self-Improvement Demonstration")
    demo_ex = devset[0]  # "What prize did the PhD supervisor of the inventor of GANs receive in 2018?"
    print(f"  Question: {demo_ex.question}")
    print(f"  Gold answer: {demo_ex.answer}\n")

    pred_before = rag(question=demo_ex.question)
    pred_after = optimised_rag(question=demo_ex.question)

    print("  BEFORE optimisation:")
    print(f"    Answer: {pred_before.answer}")
    print(f"    Reasoning: {pred_before.reasoning[:250]}...")
    print(f"    Confidence: {getattr(pred_before, 'confidence', 'N/A')}  |  Verified: {getattr(pred_before, 'verification_status', 'N/A')}")
    bd_before = score_breakdown(demo_ex, pred_before)
    print(f"    Scores: {', '.join(f'{k}={v:.2f}' for k, v in bd_before.items())}")

    print("\n  AFTER optimisation:")
    print(f"    Answer: {pred_after.answer}")
    print(f"    Reasoning: {pred_after.reasoning[:250]}...")
    print(f"    Confidence: {getattr(pred_after, 'confidence', 'N/A')}  |  Verified: {getattr(pred_after, 'verification_status', 'N/A')}")
    bd_after = score_breakdown(demo_ex, pred_after)
    print(f"    Scores: {', '.join(f'{k}={v:.2f}' for k, v in bd_after.items())}")

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 7 — MULTI-PROVIDER SHOWCASE
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 7: MULTI-PROVIDER SHOWCASE")

    providers = get_all_providers()

    if len(providers) < 2:
        print("  Skipping multi-provider comparison (need >= 2 providers).")
    else:
        showcase_q = (
            "What prize did the PhD supervisor of the inventor of GANs receive "
            "in 2018?"
        )
        print(f"  Question: {showcase_q}")
        print(f"  Expected: The ACM Turing Award\n")

        for name, (model_string, extra_kwargs) in providers.items():
            try:
                lm = dspy.LM(
                    model_string, cache=False, num_retries=1, **extra_kwargs
                )
                dspy.configure(lm=lm)
                provider_rag = MultiHopRAG(k_per_hop=3)

                start = time.time()
                pred = provider_rag(question=showcase_q)
                elapsed = time.time() - start

                print(f"  --- {name} ({elapsed:.2f}s) ---")
                print(f"  Sub-questions: {pred.sub_questions}")
                print(f"  Answer: {pred.answer}")
                print(f"  Confidence: {getattr(pred, 'confidence', 'N/A')}  |  Verified: {getattr(pred, 'verification_status', 'N/A')}")
                print(f"  Reasoning: {pred.reasoning[:200]}...")
            except Exception as e:
                print(f"  --- {name} ---")
                print(f"  Error: {e}")
            print()

    # Restore primary LM
    dspy.configure(lm=primary_lm)

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 8 — SAVE & SUMMARY
    # ══════════════════════════════════════════════════════════════════
    banner("PHASE 8: SAVE & SUMMARY")

    save_path = _THIS_DIR / "optimised_multi_hop_rag.json"
    optimised_rag.save(str(save_path))
    print(f"  Saved optimised pipeline to: {save_path}")
    print("  This JSON contains the learned demonstrations for each sub-module.")
    print("  Load in production with: program.load('optimised_multi_hop_rag.json')\n")

    print(f"  {'─' * 60}")
    print(f"  FINAL SUMMARY")
    print(f"  {'─' * 60}")
    print(f"  Knowledge Base    : {total} interconnected passages across {len(domains)} domains")
    print(f"  Pipeline          : Multi-Hop RAG (decompose → retrieve → synthesise → verify)")
    print(f"  Optimisation      : GEPA (Generate-Evaluate-Propose-Apply)")
    print(f"  Optimiser         : dspy.BootstrapFewShot (4 demos, 2 rounds)")
    print(f"  Retrieval         : BM25 scoring with topic/entity bonuses")
    print(f"  Verification      : Answer verification with automatic retry")
    print(f"  Primary LM        : {primary_name}")
    print(f"  Training examples : {len(trainset)}")
    print(f"  Dev examples      : {len(devset)}")
    print(f"  Baseline Score    : {baseline_score:.1f}%")
    print(f"  Optimised Score   : {optimised_score:.1f}%")
    print(f"  Improvement       : {optimised_score - baseline_score:+.1f}%")
    print(f"  Providers tested  : {len(providers)}")
    print(f"  {'─' * 60}")
    print()
    print("  Key takeaways:")
    print("    1. Multi-hop RAG decomposes complex questions into sub-questions")
    print("    2. Each sub-question drives a separate retrieval hop (BM25-scored)")
    print("    3. Evidence from all hops is synthesised with chain-of-thought")
    print("    4. Answer verification catches hallucinations and unsupported claims")
    print("    5. Automatic retry with expanded retrieval on low confidence")
    print("    6. GEPA automatically improves the pipeline by selecting")
    print("       the best few-shot demonstrations — no manual prompt engineering")
    print("    7. The same optimised pipeline works across providers")
    print()

    banner("DEMO COMPLETE", "═")
    print(f"  Total runtime: {time.time() - overall_start:.1f}s\n")


if __name__ == "__main__":
    main()
