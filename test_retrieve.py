from src.task9_retrieval_pipeline import retrieve

query = "Điều kiện để nhận học bổng khuyến khích học tập"
print(f"QUERY: {query}")
print("="*60)
results = retrieve(query, top_k=5)
for i, r in enumerate(results):
    print(f"{i+1}. [Score: {r.get('final_score', r.get('score'))}] {r['content'][:100].replace('\n', ' ')}...")
