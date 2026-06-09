"""
Multi-Hop RAG Pipeline – Advanced DSPy Modules
=================================================
Defines the DSPy signatures and modules that form the enhanced multi-hop
RAG pipeline with answer verification and automatic retry:

  1. QueryDecomposition  – breaks complex question into ordered sub-questions
  2. MultiHopSynthesis   – synthesises answer from multi-hop retrieved context
  3. AnswerVerification  – verifies answer is fully supported by evidence
  4. MultiHopRAG         – full pipeline: decompose → retrieve → synthesise → verify

Pipeline architecture:
  Decompose → Multi-Hop Retrieve → Synthesise → Verify → (Retry if needed)

The module follows the standard DSPy Module pattern:
  • ``__init__`` declares sub-modules (signatures wrapped by prompting strategies)
  • ``forward``  defines control-flow with verification and retry logic
"""

import dspy

# Local imports — resolved at runtime via sys.path set in run.py
from knowledge_base import multi_hop_retrieve, retrieve


# ══════════════════════════════════════════════════════════════════════
#  SIGNATURES
# ══════════════════════════════════════════════════════════════════════

class QueryDecomposition(dspy.Signature):
    """Break a complex multi-hop question into 2-4 simpler, ordered sub-questions.

    Each sub-question should target a single fact or relationship.
    Order the sub-questions so that earlier answers inform later ones
    (e.g., identify an entity first, then ask about that entity).
    Together the sub-questions must cover ALL the information needed
    to answer the original question.
    """
    question: str = dspy.InputField(
        desc="A complex question requiring multi-hop reasoning across multiple sources"
    )
    sub_questions: list[str] = dspy.OutputField(
        desc=(
            "A list of 2-4 simpler sub-questions, ordered by dependency, "
            "whose answers combine to fully answer the original question"
        )
    )


class MultiHopSynthesis(dspy.Signature):
    """Given retrieved context passages and a complex question, reason step-by-step
    through the evidence — explicitly connecting facts from different passages —
    and produce a concise, accurate final answer.

    You MUST:
    1. Identify the relevant facts from at least 2 different passages
    2. Explicitly state how these facts connect to each other
    3. Show the logical chain from evidence to conclusion
    4. Give a concise final answer that directly addresses the question
    """
    context: list[str] = dspy.InputField(
        desc="Retrieved passages from the knowledge base, from multiple retrieval hops"
    )
    question: str = dspy.InputField(
        desc="The original complex multi-hop question to answer"
    )
    reasoning: str = dspy.OutputField(
        desc=(
            "Detailed step-by-step reasoning that: (1) identifies key facts from "
            "different passages, (2) connects them logically, and (3) derives "
            "the final answer. Must reference at least two distinct facts."
        )
    )
    answer: str = dspy.OutputField(
        desc="The concise final answer derived from the multi-hop reasoning"
    )


class AnswerVerification(dspy.Signature):
    """Verify that a proposed answer to a multi-hop question is fully supported
    by the retrieved evidence passages.

    Check carefully that:
    1. Every claim in the answer is traceable to specific passages
    2. The reasoning chain is logically valid (no gaps or leaps)
    3. No information is hallucinated or assumed beyond the evidence
    4. The answer directly and completely addresses the question
    """
    context: list[str] = dspy.InputField(
        desc="The retrieved passages used as evidence"
    )
    question: str = dspy.InputField(
        desc="The original multi-hop question"
    )
    proposed_answer: str = dspy.InputField(
        desc="The answer to verify against the evidence"
    )
    proposed_reasoning: str = dspy.InputField(
        desc="The reasoning chain that produced the proposed answer"
    )
    is_supported: bool = dspy.OutputField(
        desc="True if the answer is fully supported by the evidence, False otherwise"
    )
    confidence: str = dspy.OutputField(
        desc=(
            "Confidence level: 'high' (answer clearly and fully supported), "
            "'medium' (mostly supported with minor gaps), or "
            "'low' (weak or no support from evidence)"
        )
    )
    verified_answer: str = dspy.OutputField(
        desc=(
            "The corrected/refined answer if issues were found, "
            "or the same answer if it is correct"
        )
    )


# ══════════════════════════════════════════════════════════════════════
#  MODULES
# ══════════════════════════════════════════════════════════════════════

class MultiHopRAG(dspy.Module):
    """
    Advanced Self-Improving Multi-Hop RAG pipeline with answer verification.

    Forward pass:
      1. **Decompose** – Break the question into ordered sub-questions
      2. **Retrieve**  – Multi-hop retrieval across all sub-questions
      3. **Synthesise** – Chain-of-thought reasoning over all passages
      4. **Verify**    – Cross-check answer against evidence (configurable)
      5. **Retry**     – If unsupported, retry with expanded retrieval

    Features:
      • Answer verification catches hallucinations and unsupported claims
      • Automatic retry with expanded retrieval on low confidence
      • Robust handling of malformed sub-question outputs
      • Configurable retrieval depth (k_per_hop) and verification
      • Full trace output (sub_questions, context, reasoning, confidence)

    The module is designed to be optimised by DSPy's BootstrapFewShot (or other
    optimisers), which will automatically select the best demonstrations for
    each sub-module.
    """

    def __init__(self, k_per_hop: int = 3, max_retries: int = 1, verify: bool = True):
        super().__init__()
        self.k_per_hop = k_per_hop
        self.max_retries = max_retries
        self.verify = verify
        self.decompose = dspy.ChainOfThought(QueryDecomposition)
        self.synthesise = dspy.ChainOfThought(MultiHopSynthesis)
        self.verifier = dspy.ChainOfThought(AnswerVerification)

    def _ensure_sub_questions(self, sub_questions) -> list[str]:
        """Ensure sub_questions is a proper list of strings."""
        if isinstance(sub_questions, str):
            # LM returned a string instead of a list — parse it
            parts = [sq.strip() for sq in sub_questions.split("?") if sq.strip()]
            return [p + "?" if not p.endswith("?") else p for p in parts]
        if isinstance(sub_questions, list):
            return [str(sq) for sq in sub_questions if sq]
        return [str(sub_questions)]

    def forward(self, question: str) -> dspy.Prediction:
        # ── Step 1: Decompose into sub-questions ───────────────────
        decomposition = self.decompose(question=question)
        sub_questions = self._ensure_sub_questions(decomposition.sub_questions)

        # ── Step 2: Multi-hop retrieval ────────────────────────────
        context = multi_hop_retrieve(
            original_query=question,
            sub_queries=sub_questions,
            k_per_hop=self.k_per_hop,
        )

        # ── Step 3: Synthesise answer ──────────────────────────────
        synthesis = self.synthesise(context=context, question=question)
        answer = synthesis.answer
        reasoning = synthesis.reasoning

        confidence = "high"
        verification_status = "skipped"

        # ── Step 4: Verify answer (if enabled) ─────────────────────
        if self.verify:
            try:
                verification = self.verifier(
                    context=context,
                    question=question,
                    proposed_answer=answer,
                    proposed_reasoning=reasoning,
                )
                confidence = getattr(verification, "confidence", "medium") or "medium"
                is_supported = verification.is_supported
                # Handle string "True"/"False" from LM
                if isinstance(is_supported, str):
                    is_supported = is_supported.strip().lower() in ("true", "yes", "1")
                verification_status = "supported" if is_supported else "unsupported"

                # Use verified/corrected answer if provided
                if hasattr(verification, "verified_answer") and verification.verified_answer:
                    answer = verification.verified_answer

                # ── Step 5: Retry on unsupported answer ────────────
                if not is_supported and self.max_retries > 0:
                    # Expand retrieval with more passages per hop
                    expanded_context = multi_hop_retrieve(
                        original_query=question,
                        sub_queries=sub_questions,
                        k_per_hop=self.k_per_hop + 2,
                    )
                    # Also retrieve for the original question with higher k
                    extra = retrieve(question, k=self.k_per_hop + 3)
                    seen = set(expanded_context)
                    for p in extra:
                        if p not in seen:
                            expanded_context.append(p)
                            seen.add(p)

                    # Re-synthesise with expanded context
                    retry_synthesis = self.synthesise(
                        context=expanded_context, question=question
                    )
                    answer = retry_synthesis.answer
                    reasoning = retry_synthesis.reasoning
                    context = expanded_context

                    # Re-verify
                    retry_verify = self.verifier(
                        context=context,
                        question=question,
                        proposed_answer=answer,
                        proposed_reasoning=reasoning,
                    )
                    retry_confidence = getattr(retry_verify, "confidence", "medium") or "medium"
                    confidence = retry_confidence
                    retry_supported = retry_verify.is_supported
                    if isinstance(retry_supported, str):
                        retry_supported = retry_supported.strip().lower() in ("true", "yes", "1")
                    verification_status = (
                        "supported_after_retry" if retry_supported
                        else "unsupported_after_retry"
                    )
                    if hasattr(retry_verify, "verified_answer") and retry_verify.verified_answer:
                        answer = retry_verify.verified_answer

            except Exception:
                # Verification failed (e.g., LM error) — use unverified answer
                confidence = "unknown"
                verification_status = "verification_error"

        return dspy.Prediction(
            answer=answer,
            reasoning=reasoning,
            sub_questions=sub_questions,
            context=context,
            confidence=confidence,
            verification_status=verification_status,
        )
