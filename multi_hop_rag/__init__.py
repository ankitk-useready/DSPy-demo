# Self-Improving Multi-Hop RAG with Automatic GEPA Optimization
#
# Pipeline architecture:
#   Decompose → Multi-Hop Retrieve (BM25) → Synthesise → Verify → (Retry)
#
# Components:
#   knowledge_base  — 41 interconnected passages with BM25-based retrieval
#   pipeline        — DSPy modules (QueryDecomposition, MultiHopSynthesis,
#                     AnswerVerification, MultiHopRAG)
#   dataset         — 23 multi-hop examples with weighted composite metrics
#   run             — 9-phase GEPA orchestrator with error handling
