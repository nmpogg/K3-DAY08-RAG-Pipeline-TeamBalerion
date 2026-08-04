from src.task5_semantic_search import semantic_search
from src.task6_lexical_search import lexical_search
from src.task7_reranking import rerank

query = "Điều kiện để nhận học bổng khuyến khích học tập"
print(f"\n--- SEMANTIC ---")
for c in semantic_search(query, top_k=2):
    print(c["content"])
print(f"\n--- LEXICAL ---")
for c in lexical_search(query, top_k=2):
    print(c["content"])
