import json
from src.task5_semantic_search import semantic_search
from src.task6_lexical_search import lexical_search
from src.task7_reranking import rerank_rrf, rerank
from src.task9_retrieval_pipeline import retrieve

query = "Quy định về liêm chính học thuật"
print(f"QUERY: {query}\n" + "="*80)

# 1. SEMANTIC
print("\n--- 1. SEMANTIC SEARCH (Top 3) ---")
dense = semantic_search(query, top_k=3)
for i, d in enumerate(dense):
    print(f"  [{d['score']:.4f}] {d['content'][:100].replace('\n', ' ')}...")

# 2. LEXICAL
print("\n--- 2. LEXICAL SEARCH (Top 3) ---")
sparse = lexical_search(query, top_k=3)
for i, d in enumerate(sparse):
    print(f"  [{d['score']:.4f}] {d['content'][:100].replace('\n', ' ')}...")

# 3. RRF (Merge)
print("\n--- 3. RRF (Merge Semantic + Lexical, Top 3) ---")
# To get enough overlap, usually we fetch k=10
dense_10 = semantic_search(query, top_k=10)
sparse_10 = lexical_search(query, top_k=10)
merged = rerank_rrf([dense_10, sparse_10], top_k=3)
for i, d in enumerate(merged):
    print(f"  [{d['score']:.6f}] {d['content'][:100].replace('\n', ' ')}...")

# 4. CROSS-ENCODER RERANKING
print("\n--- 4. CROSS-ENCODER RERANKING (Top 3 from merged) ---")
# Feed top 10 merged to cross-encoder
merged_10 = rerank_rrf([dense_10, sparse_10], top_k=10)
reranked = rerank(query, merged_10, top_k=3, method="cross_encoder")
for i, d in enumerate(reranked):
    print(f"  [{d['score']:.4f}] {d['content'][:100].replace('\n', ' ')}...")

# 5. FULL PIPELINE (retrieve function)
print("\n--- 5. FULL RETRIEVAL PIPELINE (retrieve function, Top 3) ---")
final_results = retrieve(query, top_k=3)
for i, d in enumerate(final_results):
    print(f"  [{d['score']:.4f}] [{d.get('source', 'unknown')}] {d['content'][:100].replace('\n', ' ')}...")
