"""
Multi-Hop RAG Dataset & Metrics
==================================
Provides:
  • ``build_dataset()``     – 15 training + 8 development multi-hop examples
  • ``multi_hop_metric()``  – composite metric (correctness, reasoning quality,
                              multi-hop evidence, completeness) used by GEPA
  • ``score_breakdown()``   – returns per-dimension scores for diagnostics

Every question is carefully designed to require combining information from
**at least two** passages in the knowledge base.
"""

import re

import dspy


# ══════════════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════════════

def build_dataset() -> tuple[list[dspy.Example], list[dspy.Example]]:
    """
    Build training (15) and development (8) sets of multi-hop questions.

    Each example has:
      • question – a multi-hop question requiring 2-3 fact combinations
      • answer   – the gold-standard concise answer
      • hops     – a short description of the reasoning chain (for reference)
    """
    examples = [
        # ── Training set (15 examples) ─────────────────────────────

        # 2-hop: ImageNet → Fei-Fei Li → Stanford
        dspy.Example(
            question="At which university did the creator of ImageNet work?",
            answer="Stanford University",
            hops="ImageNet → created by Fei-Fei Li → professor at Stanford",
        ),
        # 2-hop: Hinton → U of Toronto → Canada
        dspy.Example(
            question="In which country is the university where Geoffrey Hinton was a professor?",
            answer="Canada",
            hops="Hinton → University of Toronto → Toronto, Canada",
        ),
        # 2-hop: GANs → Goodfellow → supervised by Bengio
        dspy.Example(
            question="Who supervised the PhD of the inventor of Generative Adversarial Networks?",
            answer="Yoshua Bengio",
            hops="GANs → invented by Ian Goodfellow → PhD supervised by Yoshua Bengio",
        ),
        # 2-hop: AlphaGo → DeepMind → acquired by Google
        dspy.Example(
            question="What company acquired the organization that created AlphaGo?",
            answer="Google (Alphabet)",
            hops="AlphaGo → created by DeepMind → acquired by Google/Alphabet in 2014",
        ),
        # 3-hop: Turing Award + U of Montreal → Bengio → founded MILA → Montreal
        dspy.Example(
            question=(
                "In which city was the AI research institute founded by the researcher "
                "who won the 2018 Turing Award and works at the University of Montreal?"
            ),
            answer="Montreal",
            hops="2018 Turing Award + University of Montreal → Bengio → founded MILA → Montreal",
        ),
        # 3-hop: ImageNet 2012 → AlexNet → Krizhevsky → supervisor Hinton
        dspy.Example(
            question=(
                "What was the name of the neural network that won the ImageNet challenge "
                "in 2012, and who was its lead creator's PhD supervisor?"
            ),
            answer="AlexNet, supervised by Geoffrey Hinton",
            hops="ImageNet 2012 winner → AlexNet → Alex Krizhevsky → PhD supervisor Geoffrey Hinton",
        ),
        # 3-hop: Hinton PhD student → Sutskever → co-founded OpenAI → launched ChatGPT
        dspy.Example(
            question=(
                "What technology company co-founded by a PhD student of Geoffrey Hinton "
                "launched ChatGPT?"
            ),
            answer="OpenAI",
            hops="Hinton PhD student → Ilya Sutskever → co-founded OpenAI → launched ChatGPT",
        ),
        # 3-hop: acquired by Google for $500M → DeepMind → AlphaGo → defeated Lee Sedol 2016
        dspy.Example(
            question=(
                "In what year did the company that was acquired by Google for approximately "
                "500 million dollars achieve its famous Go victory?"
            ),
            answer="2016",
            hops="acquired by Google $500M → DeepMind → AlphaGo → defeated Lee Sedol March 2016",
        ),
        # 2-hop: attention mechanism → Bahdanau, Cho, Bengio → foundational for Transformer
        dspy.Example(
            question=(
                "Which 2018 Turing Award winner co-authored the 2014 paper that introduced "
                "the attention mechanism foundational to the Transformer?"
            ),
            answer="Yoshua Bengio",
            hops="attention mechanism 2014 → Bahdanau, Cho, Bengio → Bengio won 2018 Turing Award",
        ),
        # 2-hop: Google Brain co-founder → Andrew Ng → Stanford professor
        dspy.Example(
            question="At which institution did the co-founder of Google Brain serve as a professor?",
            answer="Stanford University",
            hops="Google Brain co-founder → Andrew Ng → professor at Stanford",
        ),
        # 2-hop: 2018 Turing Award → Hinton → popularized backpropagation
        dspy.Example(
            question=(
                "What algorithm, popularized by a 2018 Turing Award winner, is used "
                "to train neural networks via gradient descent?"
            ),
            answer="Backpropagation",
            hops="2018 Turing Award → Hinton → popularized backpropagation (1986 Nature paper)",
        ),
        # 3-hop: London-based → DeepMind → AlphaGo → defeated Lee Sedol → Seoul, South Korea
        dspy.Example(
            question=(
                "In which country was the match held where an AI created by a "
                "London-based company defeated a Go world champion?"
            ),
            answer="South Korea",
            hops="London-based company → DeepMind → AlphaGo → Lee Sedol match → Seoul, South Korea",
        ),
        # 2-hop: Meta Chief AI Scientist → Yann LeCun → pioneered CNNs
        dspy.Example(
            question="What type of neural network was pioneered by the Chief AI Scientist at Meta?",
            answer="Convolutional Neural Networks (CNNs)",
            hops="Meta Chief AI Scientist → Yann LeCun → pioneered CNNs (LeNet, 1989)",
        ),
        # 2-hop: co-founded online education platform → Andrew Ng → Coursera → Stanford
        dspy.Example(
            question=(
                "Which university is home to the AI professor who co-founded a "
                "major online education platform?"
            ),
            answer="Stanford University",
            hops="co-founded online education platform → Andrew Ng → Coursera → Stanford",
        ),
        # 3-hop: Andrew Ng → co-founded Google Brain → Vaswani at Google Brain → Transformer
        dspy.Example(
            question=(
                "What model architecture was introduced in a paper authored at the "
                "same research lab co-founded by Andrew Ng?"
            ),
            answer="The Transformer architecture",
            hops="Andrew Ng → co-founded Google Brain → Vaswani at Google Brain → Transformer (2017)",
        ),

        # ── Development set (8 examples) ──────────────────────────

        # 3-hop: GANs → Goodfellow → supervised by Bengio → 2018 Turing Award
        dspy.Example(
            question="What prize did the PhD supervisor of the inventor of GANs receive in 2018?",
            answer="The ACM Turing Award",
            hops="GANs → Goodfellow → supervised by Bengio → 2018 ACM Turing Award",
        ),
        # 3-hop: 100M users in 2 months → ChatGPT → OpenAI → San Francisco
        dspy.Example(
            question=(
                "In which city is the company that launched the chatbot which reached "
                "100 million users in two months headquartered?"
            ),
            answer="San Francisco",
            hops="100M users in 2 months → ChatGPT → OpenAI → headquartered in San Francisco",
        ),
        # 3-hop: Google HQ → California → Stanford (California) → Fei-Fei Li → ImageNet
        dspy.Example(
            question=(
                "What dataset was created by a professor at the university located in "
                "the same US state as Google's headquarters?"
            ),
            answer="ImageNet",
            hops="Google HQ → California → Stanford is in California → Fei-Fei Li → ImageNet",
        ),
        # 2-hop: acquired by Google + Nobel Chemistry → DeepMind → Demis Hassabis
        dspy.Example(
            question=(
                "Who co-founded the company that was acquired by Google and later "
                "won a Nobel Prize in Chemistry?"
            ),
            answer="Demis Hassabis",
            hops="acquired by Google + Nobel Prize Chemistry → DeepMind → co-founded by Hassabis",
        ),
        # 3-hop: ChatGPT → GPT → Transformer → NeurIPS 2017
        dspy.Example(
            question=(
                "At which conference was the paper published that introduced the "
                "architecture underlying ChatGPT's language models?"
            ),
            answer="NeurIPS 2017",
            hops="ChatGPT → based on GPT → GPT uses Transformer → Transformer paper → NeurIPS 2017",
        ),
        # 3-hop: deep learning revolution → AlexNet → Krizhevsky → Hinton → U of Toronto → Canada
        dspy.Example(
            question=(
                "In which country was the PhD student studying when he created the "
                "network that sparked the deep learning revolution?"
            ),
            answer="Canada",
            hops="deep learning revolution → AlexNet → Krizhevsky → PhD at U of Toronto → Canada",
        ),
        # 2-hop: AlphaGo → DeepMind → founded 2010
        dspy.Example(
            question="What year was the AI research lab that created AlphaGo founded?",
            answer="2010",
            hops="AlphaGo → created by DeepMind → DeepMind founded September 2010",
        ),
        # 2-hop: attention mechanism + University of Montreal → Bengio
        dspy.Example(
            question=(
                "Which professor at the University of Montreal co-authored the 2014 "
                "paper introducing the attention mechanism?"
            ),
            answer="Yoshua Bengio",
            hops="attention mechanism 2014 + University of Montreal → Bengio",
        ),
    ]

    # Mark input fields (DSPy needs to know which fields are inputs)
    examples = [ex.with_inputs("question") for ex in examples]

    trainset = examples[:15]
    devset = examples[15:]

    return trainset, devset


# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════

def _key_words(text: str) -> set[str]:
    """Extract meaningful (>3 chars) lower-cased words from *text*."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def _normalize_answer(text: str) -> str:
    """Normalize an answer string for robust comparison."""
    text = text.lower().strip()
    # Remove common prefixes/articles
    for prefix in ("the ", "a ", "an ", "it is ", "it was "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    # Remove parenthetical clarifications like "(Alphabet)"
    text = re.sub(r"\([^)]*\)", "", text)
    # Remove punctuation and collapse whitespace
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _answer_correctness(gold: str, predicted: str) -> float:
    """
    Compute answer correctness using multiple matching strategies.

    Strategies (in priority order):
      1. Exact match (after normalisation)        → 1.0
      2. Gold answer contained in prediction       → 0.95
      3. Prediction contained in gold              → 0.9
      4. Keyword overlap (word-level)              → proportional
      5. Short gold answer — substring match       → 1.0 or 0.0
    """
    if not predicted:
        return 0.0

    gold_norm = _normalize_answer(gold)
    pred_norm = _normalize_answer(predicted)

    # Exact match after normalisation
    if gold_norm == pred_norm:
        return 1.0

    # Gold answer contained in prediction
    if gold_norm in pred_norm:
        return 0.95

    # Prediction contained in gold
    if pred_norm and pred_norm in gold_norm:
        return 0.9

    # Keyword overlap
    gold_kw = _key_words(gold)
    if gold_kw:
        matches = sum(1 for w in gold_kw if w in predicted.lower())
        return matches / len(gold_kw)

    # Very short gold answer — substring match
    if gold.lower() in predicted.lower():
        return 1.0

    return 0.0


def score_breakdown(example, pred) -> dict[str, float]:
    """
    Return per-dimension scores (0.0-1.0 each) for diagnostics.

    Dimensions:
      • correctness  – multi-strategy matching between predicted and gold answer
      • reasoning     – reasoning trace exists, is substantive, and references entities
      • multi_hop     – reasoning shows evidence of multi-hop connections
      • completeness  – answer is non-trivial and sufficiently detailed
    """
    scores: dict[str, float] = {}

    # 1. Answer correctness (multi-strategy matching)
    if hasattr(pred, "answer") and pred.answer:
        scores["correctness"] = _answer_correctness(example.answer, pred.answer)
    else:
        scores["correctness"] = 0.0

    # 2. Reasoning quality (length + entity references)
    if hasattr(pred, "reasoning") and pred.reasoning:
        reasoning = pred.reasoning
        length = len(reasoning)
        if length > 100:
            length_score = 1.0
        elif length > 50:
            length_score = 0.75
        elif length > 20:
            length_score = 0.5
        else:
            length_score = 0.25

        # Bonus: Check if reasoning references specific named entities
        entity_count = len(re.findall(r"[A-Z][a-z]+ [A-Z][a-z]+", reasoning))
        entity_bonus = min(entity_count / 2.0, 0.25)  # up to 0.25 bonus

        scores["reasoning"] = min(length_score + entity_bonus, 1.0)
    else:
        scores["reasoning"] = 0.0

    # 3. Multi-hop evidence in reasoning
    if hasattr(pred, "reasoning") and pred.reasoning:
        reasoning_lower = pred.reasoning.lower()
        hop_indicators = [
            "first", "then", "next", "therefore", "because", "since",
            "which means", "this tells us", "combining", "from this",
            "leads to", "so", "thus", "second", "finally", "together",
            "according to", "based on", "the context states", "we can see",
            "this indicates", "consequently", "in turn", "specifically",
            "the passage", "from the evidence", "step",
        ]
        hits = sum(1 for h in hop_indicators if h in reasoning_lower)
        transition_score = min(hits / 2.0, 1.0)  # need at least 2 indicators

        # Also check for year/number references (factual grounding)
        year_refs = len(re.findall(r"\b(?:19|20)\d{2}\b", pred.reasoning))
        grounding_bonus = min(year_refs / 2.0, 0.25)

        scores["multi_hop"] = min(transition_score + grounding_bonus, 1.0)
    else:
        scores["multi_hop"] = 0.0

    # 4. Answer completeness
    if hasattr(pred, "answer") and pred.answer:
        answer_len = len(pred.answer.strip())
        if answer_len > 10:
            scores["completeness"] = 1.0
        elif answer_len > 3:
            scores["completeness"] = 0.8
        elif answer_len > 0:
            scores["completeness"] = 0.5
        else:
            scores["completeness"] = 0.0
    else:
        scores["completeness"] = 0.0

    return scores


def multi_hop_metric(example, pred, trace=None) -> float:
    """
    Composite metric for multi-hop RAG evaluation.

    Returns a normalised score (0.0-1.0) computed as the weighted average of four
    dimensions: correctness (40%), reasoning (20%), multi_hop (20%), completeness (20%).

    When called with ``trace`` (during BootstrapFewShot), returns a boolean
    (True if score ≥ 0.5) to decide whether a trace is worth keeping.
    """
    breakdown = score_breakdown(example, pred)

    # Weighted composite — correctness is most important
    weights = {
        "correctness": 0.40,
        "reasoning": 0.20,
        "multi_hop": 0.20,
        "completeness": 0.20,
    }
    composite = sum(
        breakdown.get(dim, 0.0) * w for dim, w in weights.items()
    )

    if trace is not None:
        # During bootstrapping, keep traces with decent quality
        return composite >= 0.5

    return composite
