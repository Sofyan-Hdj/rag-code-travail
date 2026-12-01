# Ablation retrieval (38 questions avec gold_docs, embeddings `bge-m3`, reranker `BAAI/bge-reranker-v2-m3-int8`)

| Mode | Hit@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Latence (ms) |
|---|---|---|---|---|---|---|
| bm25 | 0.526 | 0.645 | 0.697 | 0.697 | 0.595 | 0.2 |
| dense | 0.763 | 0.855 | 0.895 | 0.947 | 0.838 | 216.4 |
| hybrid | 0.605 | 0.724 | 0.816 | 0.895 | 0.693 | 15.1 |
| hybrid_rerank | 0.816 | 0.934 | 0.934 | 0.961 | 0.885 | 6781.2 |
