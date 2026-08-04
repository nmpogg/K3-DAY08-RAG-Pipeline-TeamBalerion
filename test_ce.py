from src.task7_reranking import rerank_cross_encoder

query = "Học phí"
candidates = [
    {"content": "Trời hôm nay rất đẹp, tôi muốn đi chơi."},
    {"content": "Học phí của trường đại học là 20 triệu một kỳ."},
    {"content": "Con gà đang gáy ò ó o ngoài sân."},
    {"content": "Chính sách học bổng dành cho sinh viên giỏi."}
]

scored = rerank_cross_encoder(query, candidates, top_k=4)
for c in scored:
    print(f"{c['rerank_score']} - {c['content']}")
