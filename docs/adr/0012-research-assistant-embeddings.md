# 0012. Research assistant v2: embedding retrieval and a calibrated refusal, fixed before any embedding is computed

- Status: accepted (scope chosen by Aayush, 2026-12-01: embeddings retrieval only, no language model)
- Date: 2026-12-01

## Context

ADR 0011 built a TF-IDF assistant. On its test questions the right file was in the top 3 for 8 of 10, but only 2 of 4 off-topic questions were refused, because a threshold set from a margin of 0.089 to 0.109 did not carry over. This note tests whether a small free embedding model ranks better and refuses better. The answer stays extractive: the tool shows passages with their file and heading and writes no prose, so it cannot state anything the documents do not say. No language model is added.

## Design

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, 22 million parameters), pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It is loaded with `transformers` (already installed, no new package) with mean pooling and L2 normalisation. The files downloaded are `model.safetensors` (90.9 MB), the tokenizer files and the configuration files, about 92 MB in total, from huggingface.co, into a cache outside the repository. Passages are embedded once and cached outside the repository. Nothing leaves the machine after the download.
- **Corpus and passages:** unchanged from ADR 0011 (public files only, 200-word passages cut at headings, literature matrix rows as passages).
- **Methods compared (K = 3), all on the development questions only:** dense (cosine similarity of the embeddings), TF-IDF (the ADR 0011 method, as the control) and hybrid (reciprocal rank fusion of the two rankings with constant 60). One method is chosen by mean reciprocal rank on the development questions. A tie goes to the simpler method (TF-IDF, then dense, then hybrid).
- **Refusal:** for the chosen method, a threshold on the top score. Thresholds are chosen on the development questions as the one that maximises the sum of the share of answerable questions answered and the share of unanswerable questions refused, with the midpoint taken if several thresholds tie. Hybrid scores are compared on the dense cosine of the top passage.
- **Questions:** all questions of ADR 0011 (20 answerable, 8 unanswerable, both halves) are development questions here, because their test half was already used once. The test set is new: 12 answerable and 10 unanswerable questions in `docs/assistant_gold.yaml` (`questions_v2`, `unanswerable_v2`), written before any embedding was computed. They are run once, after the method and threshold are fixed, and reported as they come.

## Success criterion (stated now)

The embedding assistant is adopted only if, on the new test questions, its mean reciprocal rank is at least that of TF-IDF run on the same questions and it refuses at least 7 of the 10 unanswerable ones. Otherwise TF-IDF stays the default and the result is reported. With 12 and 10 questions this decides usability, not a precise quality.

## Outcome (2026-12-01)

The 12 answerable and 10 unanswerable test questions were run once with the method and threshold fixed on the development questions (`results/tables/assistant_v2_test.csv`, development in `assistant_v2_dev.csv`).

| split | method | recall at 1 | recall at 3 | recall at 5 | mean reciprocal rank |
|---|---|---|---|---|---|
| development (20 answerable) | TF-IDF | 0.55 | 0.75 | 0.90 | 0.662 |
| development | dense | 0.50 | 0.80 | 0.90 | 0.639 |
| development | hybrid | 0.55 | 0.75 | 0.85 | 0.664 |
| test (12 answerable) | TF-IDF | 0.50 | 0.83 | 0.83 | 0.639 |
| test | dense | 0.42 | 0.75 | 0.75 | 0.569 |
| test | hybrid | 0.67 | 0.92 | 0.92 | 0.750 |

The success criterion is met. Hybrid retrieval has a mean reciprocal rank of 0.750 against 0.639 for TF-IDF on the same test questions, and at the threshold of 0.3331 it refuses 7 of the 10 unanswerable test questions, the minimum the criterion asked for. It answers all 12 answerable ones. Hybrid is now the default of `experiments/ask.py`, with a fallback to TF-IDF when the embedding model is not in the local cache.

Limits. Dense retrieval alone was worse than TF-IDF on both splits, so the gain comes from combining the two and not from the embeddings by themselves, and the development difference between the three methods (0.639 to 0.664) is within noise for 20 questions. The refusal still fails on the hardest off-topic questions: the three it answered ask for a current Brent price, a futures broker and an S&P 500 close, which are close to the subject of the documents. The criterion is met exactly at its minimum, and 12 and 10 questions are small samples, so the numbers say that the tool is usable, not how good it is. One answerable test question (the weekly refit check) was not found in the top 5.

## Guards

- Read-only, public files only, deterministic ranking for a given cache (tests as in ADR 0011, with a fake encoder so no model is needed in CI).
- The cache stores the revision and the passage hashes, and is rebuilt if either changes.

## Consequences

- The default stays TF-IDF until the criterion is met, so the tool works without a download.
- A null is acceptable and is reported. Generation with a language model remains a separate note.
- 2026-12-01, settings fixed on the development questions before the test run: MRR on the 20 version 1 answerable questions was 0.662 for TF-IDF, 0.639 for dense and 0.664 for hybrid, a spread that 20 questions cannot distinguish from noise. Hybrid was chosen by the rule (highest mean reciprocal rank). The refusal threshold is 0.3331 on the dense cosine of the top passage: it answers all 20 answerable and refuses all 8 unanswerable development questions. Settings are in `docs/assistant_v2_settings.json`.
