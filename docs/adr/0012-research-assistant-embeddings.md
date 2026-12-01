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

## Guards

- Read-only, public files only, deterministic ranking for a given cache (tests as in ADR 0011, with a fake encoder so no model is needed in CI).
- The cache stores the revision and the passage hashes, and is rebuilt if either changes.

## Consequences

- The default stays TF-IDF until the criterion is met, so the tool works without a download.
- A null is acceptable and is reported. Generation with a language model remains a separate note.
- 2026-12-01, settings fixed on the development questions before the test run: MRR on the 20 version 1 answerable questions was 0.662 for TF-IDF, 0.639 for dense and 0.664 for hybrid, a spread that 20 questions cannot distinguish from noise. Hybrid was chosen by the rule (highest mean reciprocal rank). The refusal threshold is 0.3331 on the dense cosine of the top passage: it answers all 20 answerable and refuses all 8 unanswerable development questions. Settings are in `docs/assistant_v2_settings.json`.
