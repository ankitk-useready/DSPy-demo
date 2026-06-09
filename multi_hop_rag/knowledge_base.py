"""
Multi-Hop RAG Knowledge Base
==============================
A rich, interconnected knowledge base about the history of AI and modern computing.

Passages are deliberately designed with cross-references between researchers,
institutions, technologies, and events so that answering complex questions
requires combining information from multiple passages (multi-hop reasoning).

Domains covered:
  - AI Researchers (R01-R10)
  - Institutions & Labs (I01-I08)
  - Technologies & Systems (T01-T10)
  - Events & Milestones (E01-E07)
  - Core Concepts (C01-C06)
"""

import math
import re
from collections import Counter


# ══════════════════════════════════════════════════════════════════════
#  PASSAGE STORE  –  41 interconnected passages across 5 domains
# ══════════════════════════════════════════════════════════════════════

PASSAGES = [
    # ─── Researchers ────────────────────────────────────────────────
    {
        "id": "R01",
        "text": (
            "Geoffrey Hinton is a British-Canadian cognitive psychologist and computer "
            "scientist. He was a professor at the University of Toronto for over 30 years "
            "and held a part-time position at Google Brain. He is widely regarded as one of "
            "the 'Godfathers of Deep Learning' and shared the 2018 ACM Turing Award with "
            "Yoshua Bengio and Yann LeCun for conceptual and engineering breakthroughs that "
            "made deep neural networks a critical component of computing."
        ),
        "topics": ["hinton", "toronto", "turing_award", "deep_learning", "google_brain"],
    },
    {
        "id": "R02",
        "text": (
            "Yann LeCun is a French-American computer scientist and the Chief AI Scientist "
            "at Meta (formerly Facebook). He is also a Silver Professor at New York "
            "University (NYU). LeCun is a pioneer of convolutional neural networks (CNNs) "
            "and shared the 2018 ACM Turing Award with Geoffrey Hinton and Yoshua Bengio."
        ),
        "topics": ["lecun", "nyu", "meta", "cnn", "turing_award"],
    },
    {
        "id": "R03",
        "text": (
            "Yoshua Bengio is a Canadian computer scientist born in Paris, France. He is a "
            "professor at the University of Montreal and the founder and scientific director "
            "of MILA (Quebec AI Institute). He shared the 2018 ACM Turing Award with "
            "Geoffrey Hinton and Yann LeCun. He is known for foundational contributions to "
            "recurrent neural networks, word embeddings, generative adversarial networks, "
            "and the attention mechanism."
        ),
        "topics": ["bengio", "montreal", "mila", "turing_award", "attention"],
    },
    {
        "id": "R04",
        "text": (
            "Fei-Fei Li is a Chinese-American computer scientist and professor at Stanford "
            "University. She is the co-director of the Stanford Human-Centered AI Institute "
            "(HAI). She conceived and led the creation of ImageNet, the large-scale image "
            "dataset that catalyzed the modern deep learning revolution."
        ),
        "topics": ["fei_fei_li", "stanford", "imagenet"],
    },
    {
        "id": "R05",
        "text": (
            "Demis Hassabis is a British AI researcher and entrepreneur. He co-founded "
            "DeepMind in London in 2010 alongside Shane Legg and Mustafa Suleyman. He "
            "serves as CEO of Google DeepMind. In 2024 he received the Nobel Prize in "
            "Chemistry (jointly with John Jumper) for the AlphaFold protein structure "
            "prediction system."
        ),
        "topics": ["hassabis", "deepmind", "london", "alphafold", "nobel"],
    },
    {
        "id": "R06",
        "text": (
            "Ashish Vaswani is a computer scientist who was the lead author of the landmark "
            "2017 paper 'Attention Is All You Need', which introduced the Transformer "
            "architecture. He was working at Google Brain at the time of authoring the paper. "
            "The Transformer replaced recurrence with self-attention and became the foundation "
            "of virtually all modern large language models."
        ),
        "topics": ["vaswani", "transformer", "google_brain", "attention"],
    },
    {
        "id": "R07",
        "text": (
            "Ian Goodfellow is an American-Canadian machine learning researcher who invented "
            "Generative Adversarial Networks (GANs) in 2014. He completed his PhD at the "
            "University of Montreal under the supervision of Yoshua Bengio and Aaron "
            "Courville. GANs consist of two neural networks — a generator and a "
            "discriminator — that compete against each other."
        ),
        "topics": ["goodfellow", "gans", "montreal", "bengio"],
    },
    {
        "id": "R08",
        "text": (
            "Ilya Sutskever is an Israeli-Canadian computer scientist who completed his PhD "
            "under Geoffrey Hinton at the University of Toronto. He was a co-founder and "
            "former Chief Scientist of OpenAI. He was a co-author of the AlexNet paper that "
            "won the ImageNet challenge in 2012 and helped spark the deep learning revolution."
        ),
        "topics": ["sutskever", "hinton", "toronto", "openai", "alexnet"],
    },
    {
        "id": "R09",
        "text": (
            "Alex Krizhevsky is a Ukrainian-Canadian computer scientist who designed AlexNet, "
            "the deep convolutional neural network that won the ImageNet Large Scale Visual "
            "Recognition Challenge (ILSVRC) in 2012 by a decisive margin. He completed his "
            "PhD under Geoffrey Hinton at the University of Toronto. AlexNet achieved a "
            "top-5 error rate of 15.3 percent, nearly halving the previous best."
        ),
        "topics": ["krizhevsky", "alexnet", "imagenet", "hinton", "toronto"],
    },
    {
        "id": "R10",
        "text": (
            "Andrew Ng is a British-American computer scientist who co-founded Google Brain "
            "in 2011 together with Jeff Dean and Greg Corrado. He is an adjunct professor at "
            "Stanford University. He co-founded Coursera (a major online education platform) "
            "and served as Chief Scientist at Baidu, the Chinese technology company."
        ),
        "topics": ["andrew_ng", "google_brain", "stanford", "coursera", "baidu"],
    },

    # ─── Institutions & Labs ───────────────────────────────────────
    {
        "id": "I01",
        "text": (
            "The University of Toronto is located in Toronto, Ontario, Canada. It is one of "
            "the world's leading AI research universities and is closely affiliated with the "
            "Vector Institute for Artificial Intelligence. Geoffrey Hinton's research group "
            "was based here, producing foundational work in deep learning including AlexNet."
        ),
        "topics": ["toronto", "canada", "hinton", "vector_institute"],
    },
    {
        "id": "I02",
        "text": (
            "Stanford University is located in Stanford, California, United States. It houses "
            "the Stanford Artificial Intelligence Laboratory (SAIL), founded in 1962, and the "
            "Human-Centered AI Institute (HAI). Located in the heart of Silicon Valley, it "
            "is closely connected to the tech industry."
        ),
        "topics": ["stanford", "california", "silicon_valley", "sail"],
    },
    {
        "id": "I03",
        "text": (
            "Google Brain was an AI research division at Google, founded in 2011 by Andrew "
            "Ng, Jeff Dean, and Greg Corrado. It was based in Mountain View, California. The "
            "team produced the Transformer architecture paper in 2017 and many other "
            "influential works. In April 2023, Google Brain merged with DeepMind to form "
            "Google DeepMind."
        ),
        "topics": ["google_brain", "andrew_ng", "mountain_view", "transformer"],
    },
    {
        "id": "I04",
        "text": (
            "DeepMind is an AI research laboratory founded in London, United Kingdom, in "
            "September 2010 by Demis Hassabis, Shane Legg, and Mustafa Suleyman. It was "
            "acquired by Google (Alphabet) in January 2014 for approximately 500 million "
            "dollars. DeepMind created AlphaGo, AlphaFold, and numerous other breakthrough "
            "AI systems."
        ),
        "topics": ["deepmind", "london", "hassabis", "google", "alphago", "alphafold"],
    },
    {
        "id": "I05",
        "text": (
            "OpenAI is an AI research company headquartered in San Francisco, California. It "
            "was founded in December 2015 by Sam Altman, Ilya Sutskever, Greg Brockman, and "
            "others with the mission to ensure artificial general intelligence benefits all "
            "of humanity. OpenAI created the GPT series of language models and launched "
            "ChatGPT."
        ),
        "topics": ["openai", "san_francisco", "sutskever", "gpt", "chatgpt"],
    },
    {
        "id": "I06",
        "text": (
            "MILA (the Quebec Artificial Intelligence Institute) is located in Montreal, "
            "Quebec, Canada. It was founded by Yoshua Bengio and has grown into one of the "
            "world's largest academic research centers dedicated to deep learning, with over "
            "1,000 researchers."
        ),
        "topics": ["mila", "montreal", "bengio", "canada"],
    },
    {
        "id": "I07",
        "text": (
            "Meta AI (formerly Facebook AI Research, or FAIR) is the AI research division of "
            "Meta Platforms, led by Yann LeCun as Chief AI Scientist. It is headquartered in "
            "Menlo Park, California and conducts fundamental research in computer vision, NLP, "
            "and reinforcement learning."
        ),
        "topics": ["meta", "fair", "lecun", "menlo_park"],
    },
    {
        "id": "I08",
        "text": (
            "The NYU Center for Data Science is located in New York City, New York. Yann "
            "LeCun serves as a Silver Professor of Computer Science at NYU and is a leading "
            "figure at the center. The center focuses on data science, machine learning, and "
            "AI research."
        ),
        "topics": ["nyu", "new_york", "lecun"],
    },

    # ─── Technologies & Systems ────────────────────────────────────
    {
        "id": "T01",
        "text": (
            "The Transformer architecture was introduced in the 2017 paper 'Attention Is All "
            "You Need' by Ashish Vaswani and seven co-authors at Google Brain. It was "
            "published at the NeurIPS 2017 conference. The Transformer uses self-attention "
            "mechanisms instead of recurrence, enabling massively parallel processing of "
            "sequences. It has been cited over 130,000 times and is the backbone of virtually "
            "all modern large language models."
        ),
        "topics": ["transformer", "vaswani", "google_brain", "neurips", "attention"],
    },
    {
        "id": "T02",
        "text": (
            "BERT (Bidirectional Encoder Representations from Transformers) was released in "
            "2018 by Google AI. It is a bidirectional transformer model pre-trained on large "
            "text corpora using masked language modeling and next sentence prediction. BERT "
            "set new benchmarks across 11 NLP tasks and popularized transfer learning in NLP."
        ),
        "topics": ["bert", "google", "transformer", "transfer_learning"],
    },
    {
        "id": "T03",
        "text": (
            "The GPT (Generative Pre-trained Transformer) series was created by OpenAI. "
            "GPT-1 was released in 2018, GPT-2 in 2019, GPT-3 (175 billion parameters) in "
            "2020, and GPT-4 in 2023. These autoregressive language models are built on the "
            "Transformer architecture and demonstrated increasingly powerful few-shot and "
            "zero-shot learning capabilities."
        ),
        "topics": ["gpt", "openai", "transformer", "few_shot"],
    },
    {
        "id": "T04",
        "text": (
            "AlphaGo is an AI program created by DeepMind that plays the board game Go. It "
            "defeated world champion Lee Sedol 4 games to 1 in a historic match held in "
            "Seoul, South Korea in March 2016. AlphaGo used a combination of deep neural "
            "networks and Monte Carlo tree search, trained through supervised learning from "
            "human games and reinforcement learning from self-play."
        ),
        "topics": ["alphago", "deepmind", "go", "lee_sedol", "seoul", "reinforcement_learning"],
    },
    {
        "id": "T05",
        "text": (
            "ImageNet is a large-scale hierarchical image database created by Fei-Fei Li and "
            "her research team at Stanford University. First published in 2009, it contains "
            "over 14 million labeled images organized according to the WordNet hierarchy. The "
            "associated ImageNet Large Scale Visual Recognition Challenge (ILSVRC) became the "
            "benchmark that catalyzed the deep learning revolution."
        ),
        "topics": ["imagenet", "fei_fei_li", "stanford", "ilsvrc"],
    },
    {
        "id": "T06",
        "text": (
            "AlexNet is a deep convolutional neural network designed by Alex Krizhevsky, "
            "Ilya Sutskever, and Geoffrey Hinton at the University of Toronto. It won the "
            "2012 ImageNet Large Scale Visual Recognition Challenge (ILSVRC) with a top-5 "
            "error rate of 15.3 percent, nearly halving the runner-up's error rate of 26.2 "
            "percent. AlexNet's victory is widely considered the event that ignited the "
            "modern deep learning era."
        ),
        "topics": ["alexnet", "krizhevsky", "sutskever", "hinton", "imagenet", "toronto"],
    },
    {
        "id": "T07",
        "text": (
            "Generative Adversarial Networks (GANs) are a deep learning framework invented "
            "by Ian Goodfellow in 2014 while he was a PhD student at the University of "
            "Montreal under Yoshua Bengio. A GAN consists of two neural networks — a "
            "generator that creates synthetic data and a discriminator that distinguishes "
            "real data from generated data — trained in an adversarial minimax game."
        ),
        "topics": ["gans", "goodfellow", "montreal", "bengio"],
    },
    {
        "id": "T08",
        "text": (
            "Convolutional Neural Networks (CNNs) were pioneered by Yann LeCun, who "
            "introduced the LeNet architecture in 1989 for handwritten digit recognition. "
            "CNNs use convolutional layers with learnable filters to automatically extract "
            "spatial hierarchies of features. They became the dominant architecture for "
            "computer vision tasks after AlexNet's success in 2012."
        ),
        "topics": ["cnn", "lecun", "lenet", "computer_vision"],
    },
    {
        "id": "T09",
        "text": (
            "ChatGPT is a conversational AI chatbot launched by OpenAI on November 30, 2022. "
            "Built on top of the GPT-3.5 Transformer-based language model (and later updated "
            "to GPT-4), it uses reinforcement learning from human feedback (RLHF) for "
            "alignment. ChatGPT reached an estimated 100 million monthly active users within "
            "just two months of its launch, making it the fastest-growing consumer "
            "application in history."
        ),
        "topics": ["chatgpt", "openai", "gpt", "rlhf", "transformer"],
    },
    {
        "id": "T10",
        "text": (
            "AlphaFold is an AI system developed by DeepMind for predicting protein 3D "
            "structures from amino acid sequences. AlphaFold 2 decisively won the CASP14 "
            "protein structure prediction competition in 2020. Its creators Demis Hassabis "
            "and John Jumper received the 2024 Nobel Prize in Chemistry for this work, "
            "demonstrating AI's transformative potential in the sciences."
        ),
        "topics": ["alphafold", "deepmind", "hassabis", "nobel", "protein"],
    },

    # ─── Events & Milestones ──────────────────────────────────────
    {
        "id": "E01",
        "text": (
            "The ImageNet Challenge of 2012 (ILSVRC 2012) was a turning point in AI history. "
            "Alex Krizhevsky's AlexNet, developed in Geoffrey Hinton's lab at the University "
            "of Toronto, won the challenge with dramatically better accuracy than any "
            "previous method. This event is widely considered the beginning of the modern "
            "deep learning revolution, demonstrating the power of deep neural networks and "
            "GPU-accelerated training."
        ),
        "topics": ["imagenet", "alexnet", "hinton", "toronto", "deep_learning"],
    },
    {
        "id": "E02",
        "text": (
            "The AlphaGo vs. Lee Sedol match was a historic event held in March 2016 at the "
            "Four Seasons Hotel in Seoul, South Korea. DeepMind's AlphaGo defeated the world "
            "Go champion Lee Sedol 4 games to 1. The match was watched by over 200 million "
            "viewers worldwide and demonstrated that AI could master a game long considered "
            "too complex for computers."
        ),
        "topics": ["alphago", "lee_sedol", "seoul", "deepmind", "go"],
    },
    {
        "id": "E03",
        "text": (
            "The 2018 ACM A.M. Turing Award — often called the 'Nobel Prize of Computing' "
            "— was awarded jointly to Geoffrey Hinton, Yann LeCun, and Yoshua Bengio for "
            "conceptual and engineering breakthroughs that have made deep neural networks a "
            "critical component of computing. Each recipient received one-third of the one "
            "million dollar prize."
        ),
        "topics": ["turing_award", "hinton", "lecun", "bengio"],
    },
    {
        "id": "E04",
        "text": (
            "OpenAI launched ChatGPT on November 30, 2022. It became the fastest-growing "
            "consumer application in history, reaching an estimated 100 million monthly "
            "active users by January 2023 — just two months after launch. This event brought "
            "large language models into mainstream public consciousness."
        ),
        "topics": ["chatgpt", "openai"],
    },
    {
        "id": "E05",
        "text": (
            "The Transformer paper 'Attention Is All You Need' was published at NeurIPS in "
            "December 2017. The eight authors — including lead author Ashish Vaswani — were "
            "all working at Google Brain or Google Research at the time. The paper has been "
            "cited over 130,000 times and introduced the architecture underlying GPT, BERT, "
            "and virtually all modern LLMs."
        ),
        "topics": ["transformer", "neurips", "vaswani", "google_brain"],
    },
    {
        "id": "E06",
        "text": (
            "In January 2014, Google (later Alphabet) acquired the London-based AI startup "
            "DeepMind for approximately 500 million dollars. DeepMind had been founded just "
            "over three years earlier by Demis Hassabis, Shane Legg, and Mustafa Suleyman. "
            "The acquisition gave Google one of the world's leading AI research labs."
        ),
        "topics": ["deepmind", "google", "hassabis", "acquisition"],
    },
    {
        "id": "E07",
        "text": (
            "DSPy (Declarative Self-improving Language Programs in Python) was created by "
            "Omar Khattab and collaborators at Stanford NLP. It was published at ICLR 2024 "
            "as a framework for programming — rather than prompting — language models. DSPy "
            "uses signatures, modules, and automatic optimizers to replace hand-written "
            "prompts with learnable programs."
        ),
        "topics": ["dspy", "stanford", "iclr", "optimization"],
    },

    # ─── Core Concepts ─────────────────────────────────────────────
    {
        "id": "C01",
        "text": (
            "Backpropagation is the algorithm for efficiently computing gradients in neural "
            "networks, enabling training via gradient descent. It was popularized by David "
            "Rumelhart, Geoffrey Hinton, and Ronald Williams in their influential 1986 "
            "Nature paper 'Learning representations by back-propagating errors'."
        ),
        "topics": ["backpropagation", "hinton", "gradient"],
    },
    {
        "id": "C02",
        "text": (
            "The attention mechanism for neural networks was introduced for machine "
            "translation by Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio in their "
            "2014 paper. It allows models to focus on relevant parts of the input when "
            "producing each element of the output. This mechanism became the foundation of "
            "the Transformer architecture three years later."
        ),
        "topics": ["attention", "bengio", "bahdanau", "transformer"],
    },
    {
        "id": "C03",
        "text": (
            "Self-attention (also called intra-attention) is the key innovation of the "
            "Transformer architecture. Unlike the original attention mechanism which attends "
            "across encoder and decoder, self-attention allows each position in a sequence "
            "to attend to all other positions in the same sequence. This enables capturing "
            "long-range dependencies without recurrence."
        ),
        "topics": ["self_attention", "transformer"],
    },
    {
        "id": "C04",
        "text": (
            "Transfer learning is a machine learning technique where a model trained on one "
            "task is repurposed for a different but related task. In NLP, BERT and GPT "
            "popularized the 'pre-train then fine-tune' paradigm: models are first pre-"
            "trained on large unlabeled corpora, then adapted to specific downstream tasks "
            "with minimal additional training."
        ),
        "topics": ["transfer_learning", "bert", "gpt", "fine_tuning"],
    },
    {
        "id": "C05",
        "text": (
            "Reinforcement learning (RL) is a machine learning paradigm where agents learn "
            "to make decisions by interacting with an environment and receiving rewards or "
            "penalties. AlphaGo used RL combined with supervised learning and Monte Carlo "
            "tree search to achieve superhuman Go play. RL from Human Feedback (RLHF) is "
            "also central to aligning language models like ChatGPT."
        ),
        "topics": ["reinforcement_learning", "alphago", "chatgpt", "rlhf"],
    },
    {
        "id": "C06",
        "text": (
            "Few-shot learning is the ability of a model to learn from very few examples. "
            "GPT-3, with its 175 billion parameters, demonstrated remarkable few-shot and "
            "zero-shot abilities — performing tasks given only a few examples in the prompt "
            "without any gradient updates. This capability emerged as a scaling phenomenon "
            "in large language models."
        ),
        "topics": ["few_shot", "gpt", "scaling"],
    },
]


# ══════════════════════════════════════════════════════════════════════
#  RETRIEVAL ENGINE  –  BM25-based scoring with topic & entity bonuses
# ══════════════════════════════════════════════════════════════════════

# Precompute a small stop-word set (cheap, no extra dependencies)
_STOP_WORDS = frozenset(
    "a an the is was were are been be being has had have do does did "
    "will would shall should can could may might must of in on at to for "
    "with by from and or but not no nor so yet as if it its he she they "
    "this that these those what which who whom how when where why".split()
)


def _tokenize(text: str) -> set[str]:
    """Return a set of lower-cased, non-stop-word tokens from *text*."""
    return {
        w for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
        if w not in _STOP_WORDS and len(w) > 1
    }


def _tokenize_list(text: str) -> list[str]:
    """Return a list of tokens (preserves frequency for BM25 term frequency)."""
    return [
        w for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
        if w not in _STOP_WORDS and len(w) > 1
    ]


# ── Precompute BM25 statistics at module load time ─────────────────
_DOC_COUNT = len(PASSAGES)
_DOC_TOKEN_LISTS: list[list[str]] = []
_DOC_LENGTHS: list[int] = []
_DOC_TERM_FREQ: list[Counter] = []
_DOC_FREQ: Counter = Counter()  # document frequency per term

for _p in PASSAGES:
    _tokens = _tokenize_list(_p["text"])
    _DOC_TOKEN_LISTS.append(_tokens)
    _DOC_LENGTHS.append(len(_tokens))
    _freq = Counter(_tokens)
    _DOC_TERM_FREQ.append(_freq)
    for _t in set(_tokens):
        _DOC_FREQ[_t] += 1

_AVG_DOC_LEN = sum(_DOC_LENGTHS) / _DOC_COUNT if _DOC_COUNT > 0 else 1.0


def _idf(term: str) -> float:
    """Compute IDF score using the BM25 IDF formula."""
    df = _DOC_FREQ.get(term, 0)
    return math.log((_DOC_COUNT - df + 0.5) / (df + 0.5) + 1.0)


def _bm25_score(
    query_tokens: set[str], doc_idx: int, k1: float = 1.5, b: float = 0.75
) -> float:
    """Compute BM25 score for a query against a specific document."""
    doc_len = _DOC_LENGTHS[doc_idx]
    tf = _DOC_TERM_FREQ[doc_idx]
    score = 0.0
    for term in query_tokens:
        if term in tf:
            term_freq = tf[term]
            idf_val = _idf(term)
            numerator = term_freq * (k1 + 1.0)
            denominator = term_freq + k1 * (1.0 - b + b * (doc_len / _AVG_DOC_LEN))
            score += idf_val * (numerator / denominator)
    return score


def _compute_bonuses(query: str, passage: dict) -> float:
    """Compute topic, exact-phrase, and named-entity bonus scores."""
    query_lower = query.lower()
    bonus = 0.0

    # Topic boost
    for topic in passage["topics"]:
        topic_words = topic.replace("_", " ")
        if topic_words in query_lower:
            bonus += 5.0
        elif any(tw in query_lower for tw in topic_words.split()):
            bonus += 2.0

    # Exact-phrase bonus: check for any 2+-word run from the query
    words = query_lower.split()
    passage_lower = passage["text"].lower()
    for i in range(len(words) - 1):
        bigram = f"{words[i]} {words[i+1]}"
        if bigram in passage_lower:
            bonus += 3.0

    # Named-entity bonus: capitalised query words matching passage text
    for word in re.findall(r"[A-Z][a-z]+", query):
        if word.lower() in passage_lower:
            bonus += 2.0

    return bonus


def retrieve(query: str, k: int = 5) -> list[str]:
    """
    Retrieve the top-*k* most relevant passages using BM25 scoring with bonuses.

    Scoring combines:
      • BM25 score (term frequency × IDF with length normalisation)
      • topic boost (if a passage's topic tag appears in the query)
      • exact-phrase bonus (if multi-word query phrases appear verbatim)
      • named-entity bonus (capitalised words matching passage text)
    """
    query_tokens = _tokenize(query)
    scored: list[tuple[float, int]] = []

    for idx, passage in enumerate(PASSAGES):
        score = _bm25_score(query_tokens, idx)
        score += _compute_bonuses(query, passage)
        scored.append((score, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [PASSAGES[idx]["text"] for _, idx in scored[:k]]


def retrieve_with_scores(query: str, k: int = 5) -> list[tuple[str, float, str]]:
    """
    Retrieve top-*k* passages with relevance scores and passage IDs.

    Returns a list of ``(text, score, passage_id)`` tuples, sorted by descending score.
    Useful for analytics and debugging retrieval quality.
    """
    query_tokens = _tokenize(query)
    scored: list[tuple[float, int]] = []

    for idx, passage in enumerate(PASSAGES):
        score = _bm25_score(query_tokens, idx)
        score += _compute_bonuses(query, passage)
        scored.append((score, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        (PASSAGES[idx]["text"], score, PASSAGES[idx]["id"])
        for score, idx in scored[:k]
    ]


def multi_hop_retrieve(
    original_query: str,
    sub_queries: list[str],
    k_per_hop: int = 3,
) -> list[str]:
    """
    Multi-hop retrieval: run *retrieve* for each sub-query **and** for the
    original query, merge results, and deduplicate while preserving order.

    Uses BM25 scoring to ensure the most relevant passages float to the top.
    """
    seen: set[str] = set()
    results: list[str] = []

    # Retrieve for the original query first (for global context)
    for passage in retrieve(original_query, k=k_per_hop):
        if passage not in seen:
            seen.add(passage)
            results.append(passage)

    # Retrieve for each decomposed sub-query
    for sq in sub_queries:
        if not sq or not isinstance(sq, str):
            continue
        for passage in retrieve(sq, k=k_per_hop):
            if passage not in seen:
                seen.add(passage)
                results.append(passage)

    return results


def get_passage_count() -> int:
    """Return the total number of passages in the knowledge base."""
    return len(PASSAGES)


def get_domain_counts() -> dict[str, int]:
    """Return passage counts grouped by domain prefix."""
    counts: dict[str, int] = {}
    prefix_map = {
        "R": "Researchers",
        "I": "Institutions",
        "T": "Technologies",
        "E": "Events & Milestones",
        "C": "Core Concepts",
    }
    for p in PASSAGES:
        prefix = p["id"][0]
        label = prefix_map.get(prefix, "Other")
        counts[label] = counts.get(label, 0) + 1
    return counts
