# AI Article Rectification Challenge

> **Submission notes are in [Solution: a surgical AI editor](#solution-a-surgical-ai-editor) below.**
> The original challenge description follows that section, unchanged.

## Solution: a surgical AI editor

### Quick start

```bash
pip install -r requirements.txt
cp env.example .env          # fill in LLM_API_KEY (LLM_API_BASE / LLM_MODEL_NAME are pre-filled)
python rectifier.py rectify-all
```

The command writes all 104 files to `rectified_articles/`. It needs no manual steps and never stops early:
if anything fails for an article, that article falls back to its cleaned original text and the batch carries on.
No third-party services are used other than the provided LiteLLM endpoint (`openai/gpt-oss-120b`).

### Core idea: the LLM never rewrites the article

Asking an LLM to "return the corrected article" rewords correct text, and the README forbids that. So in this pipeline
the model only returns a list of **span edits**:

```json
{"find": "detained around 3,000 South Korean", "replace": "detained around 300 South Korean", "evidence": "<verbatim source quote>"}
```

Plain Python applies those edits with exact string replacement. Every character that is not inside an approved
edit is preserved byte-for-byte, so the surrounding text cannot change by construction. The prompt alone doesn't have
to guarantee it.

### Pipeline

```
 AI article ──► 1. split_article ──► article text ─────────────────────────────┐
                    (regex)      └─► "Error Annotations" block                   │
                                         │                                       │
                                  2. hints_to_edits (code)                       │
                                     clean annotations → minimal edits           │
                                         │ vague / unlocatable annotations       │
 source article ─────────────────► 3. propose_edits  (LLM call #1) ◄─────────────┤
                                     minimal edits + verbatim evidence           │
                                         │                                       │
                                  4. review_edits    (LLM call #2) ◄─────────────┘
                                     keep / reject / revise each edit,
                                     shown the sentence as it would read after the edit,
                                     then a sentence-by-sentence sweep for misses
                                         │
                                  5. filter_llm_edits (code)
                                     model-originated edits need a VERBATIM source quote
                                         │
                                  6. apply_edits (code)
                                     whole-word exact / quote-tolerant replacement,
                                     seam clean-up ("a a", a→an), never guesses
                                         │
                                         ▼
                              rectified_articles/article_XXX.txt
```

| Step | Type | Why it exists |
|---|---|---|
| 1. Strip annotations | regex | 101 of 104 AI articles end with an `**Error Annotations:**` JSON block (2 variants, 1 with a ``` fence). The README forbids JSON in the output, so it is removed deterministically. |
| 2. Annotations → edits | code | 280 of 398 annotations are a clean "wrong phrase → corrected phrase" pair. They are located in the article and reduced to a character-level minimal edit (common prefix/suffix trimmed), so they cost no tokens and can't be paraphrased. |
| 3. Propose | LLM | Handles vague annotations (e.g. "no claim of subsidies") and finds errors the annotations missed, by checking against the source. |
| 4. Review | LLM | A second read checks each proposal against the source and the after-edit sentence, revises edits that copy source wording or leave contradictions, and sweeps for misses. |
| 5. Grounding filter | code | The main cause of over-correction was edits justified by the model's own reasoning ("source implies…"). An edit not backed by an annotation is applied only if its evidence appears **verbatim** in the source. |
| 6. Apply | code | Whole-word matching (so `Solution`→`Solutions` can't produce `Solutionss`), quote/whitespace-tolerant fallback, repeated short facts (a wrong year in a heading *and* a paragraph) fixed everywhere, and seam clean-up (`a a`, `a aluminium` → `an aluminium`). |

### Key assumptions and design choices

1. **The source article is ground truth.** An article statement counts as an error only when the source *contradicts*
   it. Statements the source doesn't mention are left alone, because the human references keep such sentences
   (e.g. article_006).
2. **The leaked annotations are used, openly, as strong hints.** In the 10 human references, the human edits match the
   annotations almost one-to-one, including fixes the source can't confirm (e.g. "4/20 → 5/19" in article_006).
   Policy: apply an annotation's correction unless the source contradicts it. The annotations are never trusted
   blindly as text: their quoted "error" often doesn't match the article word-for-word (51 of 389), 2 blocks are
   invalid JSON (a tolerant regex parser handles them), and 3 articles have none. Those articles rely entirely on
   the source-grounded LLM path.
3. **Notation is not a fact.** `₹1,49,900` vs `Rs. 1,49,900`, `aluminium` vs `aluminum`, `3,000-nits` vs `3,000 nits`
   are left as written. A code check skips edits that change only notation, and if the article uses `₹`, any
   replacement that introduces `Rs.` is converted to `₹`.
4. **Preservation is worth more than reaching every possible fix.** If an edit's `find` text can't be located, it is
   skipped, never guessed. Very long spans (more than 700 characters) are rejected as disguised rewrites.
5. **Always produce output.** Retries with exponential backoff, explicit `max_tokens` (the proxy's default of 3,072
   tokens was used up by reasoning and returned empty answers), a JSON-repair retry, and three layers of fallback
   (review failure → first-pass edits; pipeline failure → cleaned article; worker crash → cleaned article saved by
   the batch runner).

### Evaluation

`evaluate.py` compares output against the 10 human references (backed up to `reference_rectified/`, because
`rectify-all` overwrites `rectified_articles/article_001-010.txt`). Everything is word-level and ignores whitespace:

```bash
python evaluate.py --show-diff
```

| Metric (10 reference articles) | Do nothing (cleaned AI text) | This pipeline |
|---|---|---|
| Identical to human reference | 0 / 10 | 2 / 10 |
| Mean word similarity to reference | 0.9480 | 0.9691 |
| Human edit hunks reproduced exactly | 0 / 78 | 44 / 78 |
| Words changed that the human did not change | 0 | 20 |

Where we still differ from the human, it is mostly because the human editor rewrote more freely than a surgical
editor should: article_004's reference rewrites whole sentences, and article_001's reference changes "unveiled"
to "has launched". In a few cases (e.g. article_003's heading "Small cars are the biggest losers", which the source
contradicts) the pipeline fixes an error the reference left in.

### Cost

About **$0.66 for a full 104-article run** (208 LLM calls, reasoning effort `medium`). All development,
including every benchmark iteration, stayed well inside the $3 budget (see `python budget_checker.py`).

### Files

| File | Purpose |
|---|---|
| `rectifier.py` | Entry point. Runs articles in parallel (`RECTIFIER_WORKERS`, default 6) and has per-article fallbacks |
| `rectification_system.py` | The pipeline (cleaning, annotation conversion, LLM propose/review, grounding filter, edit application) |
| `evaluate.py` | Scores output against the 10 human references |
| `reference_rectified/` | Untouched copy of the 10 human references |
| `logs/edits/<id>.json` | Per-article audit trail: every edit, its evidence, and whether it was applied, skipped or dropped (generated) |
| `logs/usage.jsonl` | Tokens and cost per LLM call (generated) |
| `.llm_cache/` | On-disk response cache so re-runs during development cost nothing (generated, git-ignored) |

Optional environment knobs, all with safe defaults: `RECTIFIER_WORKERS`, `RECTIFIER_REASONING_EFFORT`,
`RECTIFIER_REVIEW=0` (skip the review call), `RECTIFIER_CACHE=0`, `RECTIFIER_MAX_TOKENS`, `RECTIFIER_TIMEOUT`.

### Ideas with more time or budget

- Majority vote across 2–3 propose samples. Keep an edit only if most runs agree, to cut the variance between runs.
- Add a per-edit entailment check ("does the source support the replacement?") as a third, cheap verification call.
- Learn which kinds of edit the human editors accept (from the references) and tune the confidence threshold.

---


## Problem Statement

Large Language Models (LLMs) are excellent at fluency and structure but notorious for factual inconsistency. We have a dataset of **104 articles** generated by an AI agent based on ground-truth source documents. While the writing style is high-quality, the content contains subtle but critical inaccuracies.

The source article used to generate each article is available in the `source_articles/` folder, and the respective article generated by the AI agent is available in the `ai_generated_articles/` folder.

**Your Mission**: Develop an automated **AI Editor** pipeline. Your system must intake an imperfect AI-generated article, cross-reference it with the original Source Text, and output a rectified version.

### The Core Challenge: Accuracy vs. Preservation

The difficulty of this challenge lies in the competing constraints:

1. **Factuality**: You must fix 100% of the hallucinations and errors.
2. **Preservation**: You must barely touch the text.

Most LLMs, when asked to "fix" a text, will rewrite the entire paragraph, changing the tone, sentence structure, and phrasing. **This is strictly forbidden**. Your system must act like a surgeon, not an author. It should excise the error and stitch in the fact without leaving a scar on the surrounding prose.

### Example

**AI-Generated Content (with error):**
> "The Pacific Ocean is the largest ocean, covering approximately 63 million square kilometers of Earth's surface."

**Error:** The Pacific Ocean covers approximately 165 million square kilometers, not 63 million.

**Version 1:**
> "The Pacific Ocean is the biggest ocean, covering approximately 165 million square kilometers of Earth's surface."

❌ **Why it's wrong:** The error is fixed, but other correct parts were unnecessarily changed ("largest" → "biggest").

**Version 2:**
> "The Pacific Ocean is the largest ocean, covering approximately 165 million square kilometers of Earth's surface."

✅ **Why it's correct:** Only the error was fixed ("63 million" → "165 million"), with no other modifications to the already-correct content.

### The Dataset

You are provided with three directories:

- `source_articles/`: This folder contains the source article used to generate each article.
- `ai_generated_articles/`: The article containing errors.
- `rectified_articles/`: 10 examples showing exactly how a human editor corrected the AI text. Use these to understand the expected output format and "strictness."

## LLM API Access & Budget Constraints

We will provide you with an LLM API key to develop and deploy your **AI Editor** pipeline.

**The Budget**: You have a strict hard limit of $3.00 USD for `openai/gpt-oss-120b` model.

Based on current model pricing, this equates to approximately **10 million tokens**. This budget is sufficient, but finite. You must manage this resource effectively to cover your development, testing, and internal validation.

### Monitoring Your Spend

You are responsible for tracking your usage. We have provided a `budget_checker.py` module to help you view your remaining balance in real-time.

```bash
python budget_checker.py
```

## Expectations & Deliverables

To ensure your submission can be automatically graded, you must adhere to the following strict operational requirements.

### 1. Reproducibility via Command Line

Your system must be fully executable via the provided entry point. We will grade your submission by running exactly **one** command:

```bash
python3 rectifier.py rectify-all
```

**Requirement**: When this command finishes, the `rectified_articles/` folder must contain **all 104** rectified text files. If your code requires manual intervention, notebook cells, or complex setups to generate the files, it will be marked as incomplete.

### 2. Dependency Management

You must ensure the environment is reproducible.

- **Update** `requirements.txt`: If you use any libraries not already listed (e.g., spacy, nltk, langchain, pydantic), you **must** add them to `requirements.txt`.
- **Standard Libraries**: Do not rely on libraries that require complex system-level installs (like specific C++ compilers) unless absolutely necessary and documented.

### 3. Documentation of Third-Party Services

If your solution relies on any external APIs or third-party services (other than the provided LiteLLM key), you must strictly document them in your `README.md`.

- Example: If you use a vector database (like Pinecone) or a search API, you must explain how to set it up and provide the necessary environment variable keys in a separate `env.example` file.

### 4. Output Integrity

Your code must save the final output to the rectified_articles/ directory.

- **File Naming**: The filenames must match the original IDs (e.g., article_001.txt).
- **Content**: The files should contain only the rectified article text. Do not include markdown code blocks (like ```) or JSON artifacts in the final text files.

## Getting Started

### Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure LLM credentials in a `.env` file (copy `env.example` to `.env` and fill in the values):

   | Variable | Description | Example |
   | --- | --- | --- |
   | `LLM_API_KEY` | API key for the LLM provider | `gsk_...` |
   | `LLM_API_BASE` | Base URL of the provider's OpenAI-compatible endpoint | `https://api.groq.com/openai/v1` |
   | `LLM_MODEL_NAME` | LiteLLM model identifier used for rectification | `groq/openai/gpt-oss-120b` |

   > **Note:** If you received the problem statement **along with the API key via direct email**, use the dedicated proxy endpoint and the API key provided in that email instead:
   >
   > ```bash
   > LLM_API_KEY=<the API key from the email>
   > LLM_API_BASE="https://recllm.brahmastra.tech/"
   > LLM_MODEL_NAME=openai/gpt-oss-120b
   > ```

3. Understand the codebase structure by reviewing `rectifier.py`

### Running the Demo

```bash
# Check remaining budget
python budget_checker.py

# Check budget with usage guide
python budget_checker.py --guide

# Test on first 16 articles
python rectifier.py test

# Test on custom count
python rectifier.py test --count 5

# Process all 104 articles
python rectifier.py rectify-all
```

## Building Your Solution

### Integration Point

Plug your rectification logic into `rectifier.py` at line 51:

```python
def rectify_article(article_id: str):
    ai_generated_content = get_ai_generated_article(article_id)
    
    # PLUG YOUR CUSTOM RECTIFIER HERE
    rectified_content = run(ai_generated_content)
    ###################################
    
    save_rectified_article(article_id, rectified_content)
    return rectified_content
```

### Implementation Freedom

You have complete flexibility to design your system:
- Replace the `run()` function or build a new architecture
- Access source articles via `get_article_mapping(article_id)`
- Create multi-file systems with any structure
- Use multiple LLM calls, validation layers, or confidence scoring
- Implement any approach that effectively solves the problem

## What to Submit

1. **Complete source code** with clear documentation
2. **Updated `requirements.txt`** with all dependencies
3. Documentation: A concise README explaining your approach and system architecture.

## ⚠️ Submission Verification (Critical)

We will evaluate your submission by running the following command on our environment:

```bash
python rectifier.py rectify-all
```

**If this command fails, crashes, or requires manual intervention, your submission will be disqualified.**

Ensure that your code handles exceptions gracefully and that your logic is robust enough to process the entire batch without stopping.

## Success Tips

- **Design your evaluation metric first**—use it to iteratively improve your system
- **Start small** (5-10 articles), validate, then scale up
- **Use the 10 reference examples** in `rectified_articles/` to validate your approach
- **Optimize token usage**—you have a limited budget (~10M tokens for development)
- **Document your reasoning** for key design decisions


---

**Good luck! We're excited to see your approach to this challenge.**

