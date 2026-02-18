# so-duplicate-retrieval-lab

Duplicate question retrieval on Stack Exchange community Q&A data, comparing lexical baselines, pretrained sentence embeddings, and a trained dual encoder with graph-regularized contrastive learning.

## Dataset

**CQADupStack** (Hoogeveen et al., 2015) -- a standard benchmark for community question-answer duplicate detection derived from 12 Stack Exchange forums. We use the `programmers` domain via the MTEB-hosted version ([mteb/cqadupstack-retrieval](https://huggingface.co/datasets/mteb/cqadupstack-retrieval)).

- Corpus: **32,176** questions
- Train queries: **613** (70% of labeled queries)
- Validation queries: **131** (15%)
- Test queries: **132** (15%)
- Total relevance judgments: **1,675** query-duplicate pairs

## Systems

| System | Description |
|---|---|
| `bm25_baseline` | BM25 (Okapi) over normalized question text |
| `sbert_baseline` | Pretrained `sentence-transformers/all-MiniLM-L6-v2`, zero-shot (no fine-tuning) |
| `dual_encoder_graph` | Trained dual encoder: word embeddings + 2-layer MLP, contrastive loss with BM25 hard negatives and graph consistency regularizer |
| `ablation_contrastive_only` | Same architecture as above but without graph consistency (contrastive loss only) |

## Results

Evaluated on the held-out test split (132 queries, 32,176 corpus documents).

| System | MRR@10 | Recall@1 | Recall@10 | Recall@50 | nDCG@10 | MAP | Precision@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25_baseline | 0.1253 | 0.0909 | 0.1731 | 0.3053 | 0.1311 | 0.1217 | 0.0985 |
| **sbert_baseline** | **0.3189** | **0.1911** | **0.4131** | **0.6301** | **0.3209** | **0.2894** | **0.2424** |
| dual_encoder_graph | 0.0318 | 0.0303 | 0.0379 | 0.0492 | 0.0332 | 0.0331 | 0.0303 |
| ablation_contrastive_only | 0.0312 | 0.0303 | 0.0379 | 0.0492 | 0.0327 | 0.0325 | 0.0303 |

### Bootstrap 95% Confidence Intervals

| System | MRR@10 95% CI | Recall@10 95% CI |
|---|---|---|
| bm25_baseline | [0.0788, 0.1784] | [0.1138, 0.2383] |
| sbert_baseline | [0.2510, 0.3907] | [0.3396, 0.4900] |
| dual_encoder_graph | [0.0076, 0.0636] | [0.0076, 0.0758] |
| ablation_contrastive_only | [0.0076, 0.0625] | [0.0076, 0.0758] |

## Analysis

1. **Pretrained SBERT dominates.** The zero-shot `all-MiniLM-L6-v2` model achieves MRR@10 of 0.32 and Recall@10 of 0.41, substantially outperforming all other systems. This is expected: it was pretrained on over 1 billion sentence pairs and captures deep semantic similarity that lexical or small trained models cannot match.

2. **BM25 provides a reasonable lexical baseline.** With MRR@10 of 0.13 and Recall@50 of 0.31, BM25 retrieves some duplicates but struggles with paraphrased questions that share few surface tokens.

3. **The from-scratch dual encoder underperforms.** With only 1,211 training triplets derived from 613 queries, the word-embedding dual encoder cannot learn meaningful representations over a 32K-document corpus. The vocabulary-based approach needs substantially more training data to compete.

4. **Graph regularization shows negligible effect.** Both dual encoder variants perform nearly identically (MRR@10: 0.032 vs 0.031), consistent with the model being too undertrained for the regularizer to provide meaningful signal.

## Methodology

- **Text preprocessing**: HTML stripping, lowercasing, non-word character removal, whitespace normalization.
- **BM25**: Okapi BM25 over tokenized question text using `rank-bm25`.
- **SBERT**: Pretrained `all-MiniLM-L6-v2` from the `sentence-transformers` library, applied zero-shot via cosine similarity.
- **Dual encoder**: Token embedding (random init) with mean pooling over non-pad positions, followed by a 2-layer MLP projection head and L2 normalization.
- **Training**: Contrastive loss over (query, positive, BM25-hard-negative) triplets, with optional graph consistency term weighted by `graph_weight=0.2`.
- **Evaluation**: MRR@10, Recall@{1,10,50}, nDCG@10, MAP, Precision@1, p95 per-query latency, and paired bootstrap 95% CIs (1000 samples).

## Reproduction

```bash
pip install -r requirements.txt

# Full pipeline: data download, training, evaluation, report
python -m so_duplicate_retrieval_lab.pipelines.data --config configs/full.yaml
python -m so_duplicate_retrieval_lab.pipelines.train --config configs/full.yaml
python -m so_duplicate_retrieval_lab.pipelines.eval --config configs/full.yaml
python -m so_duplicate_retrieval_lab.pipelines.report --config configs/full.yaml
```

Outputs are written to `artifacts/`:
- `artifacts/results.json` -- full evaluation metrics
- `artifacts/report.md` -- formatted markdown report
- `artifacts/train_summary.json` -- training loss traces
- `artifacts/checkpoints/` -- model checkpoints

## Project Structure

```
so_duplicate_retrieval_lab/
  config.py              # YAML config loading
  data/
    cqadupstack.py       # CQADupStack loading from HuggingFace + train/val/test splits
  eval/
    metrics.py           # MRR, Recall, nDCG, MAP, bootstrap CI
  models/
    dual_encoder.py      # Vocabulary, DualEncoder (embedding + MLP), batch padding
  pipelines/
    data.py              # Data download and preprocessing entrypoint
    train.py             # Training loop for dual-encoder variants
    eval.py              # Evaluation of all systems (BM25, SBERT, dual encoder)
    report.py            # Markdown report generation
  training/
    dataset.py           # Triplet construction with BM25 hard negatives
  utils/
    io.py                # JSONL I/O helpers
    repro.py             # Reproducibility (seed, deterministic flags)
    text.py              # Text normalization and tokenization
configs/
  full.yaml              # Experiment configuration
```

## Limitations

- The from-scratch dual encoder is severely limited by training data size (613 queries, 1,211 triplets). Fine-tuning a pretrained transformer would be a more competitive approach.
- CQADupStack `programmers` is one of 12 Stack Exchange domains; results may not generalize to Stack Overflow proper or other domains.
- Evaluation uses exhaustive scoring over the full corpus; no approximate nearest neighbor indexing is used.
- BM25 hard negatives are computed once before training (no iterative hard negative mining).
- Latency measurements are hardware-dependent (NVIDIA RTX 4090, CUDA 12.4).

## References

- Hoogeveen, D., Verspoor, K. M., & Baldwin, T. (2015). CQADupStack: A Benchmark Data Set for Community Question-Answering Research. *Proceedings of the 20th Australasian Document Computing Symposium*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP*.
- Robertson, S. E., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*.
