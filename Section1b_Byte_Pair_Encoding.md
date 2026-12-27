# Section 1b: Byte-Pair Encoding (BPE)

Byte-Pair Encoding (BPE) is a subword tokenization algorithm that bridges the gap between character-level tokenization (compact vocabulary, long sequences) and word-level tokenization (massive vocabulary, out-of-vocabulary issues). It serves as the standard tokenization strategy for models such as GPT-2, GPT-4, and the LLaMA series.

---

## 1. Core Mechanics & Training Pipeline

BPE builds a fixed-size vocabulary iteratively by starting with basic characters or bytes and repeatedly merging the most frequent adjacent symbol pairs across a training corpus.

### Step-by-Step Training Algorithm

1. **Initialization:** Split all words in the tokenization training corpus into individual characters or raw bytes. Append a distinct end-of-word marker (e.g., `</w>`) to preserve word boundaries.
2. **Frequency Counting:** Count every adjacent pair of symbols across the entire corpus, weighted by word frequencies.
3. **Merge Selection:** Identify the adjacent pair with the highest frequency.
4. **Vocabulary Expansion:** Add the merged pair as a new single token in the vocabulary.
5. **Corpus Replacement:** Replace all occurrences of the selected pair across the corpus with the newly created token.
6. **Repeat:** Continue steps 2–5 until a predefined stopping criterion is satisfied.

---

## 2. Worked Numerical Example

Consider a simplified toy corpus with the following word counts:

| Word | Frequency |
|---|---|
| `low` | 5 |
| `lower` | 2 |
| `newest` | 6 |
| `widest` | 3 |

### Initial State

Every word is split into characters:

* `l o w </w>` (5)
* `l o w e r </w>` (2)
* `n e w e s t </w>` (6)
* `w i d e s t </w>` (3)

**Base Vocabulary:** `{'d', 'e', 'i', 'l', 'n', 'o', 'r', 's', 't', 'w', '</w>'}` (Base Size = 11)

### Merge Iterations

| Iteration | Candidate Pair Counts | Selected Pair | Merged Token | Resulting Corpus State |
|---|---|---|---|---|
| **1** | `(e, s): 6 + 3 = 9`<br>`(s, t): 6 + 3 = 9`<br>`(t, </w>): 6 + 3 = 9`<br>`(l, o): 5 + 2 = 7`<br>`(o, w): 5 + 2 = 7` | `(e, s)` *(count: 9)* | `es` | • `l o w </w>` (5)<br>• `l o w e r </w>` (2)<br>• `n e w es t </w>` (6)<br>• `w i d es t </w>` (3) |
| **2** | `(es, t): 6 + 3 = 9`<br>`(t, </w>): 6 + 3 = 9`<br>`(l, o): 7`<br>`(o, w): 7` | `(es, t)` *(count: 9)* | `est` | • `l o w </w>` (5)<br>• `l o w e r </w>` (2)<br>• `n e w est </w>` (6)<br>• `w i d est </w>` (3) |
| **3** | `(est, </w>): 6 + 3 = 9`<br>`(l, o): 7`<br>`(o, w): 7` | `(est, </w>)` *(count: 9)* | `est</w>` | • `l o w </w>` (5)<br>• `l o w e r </w>` (2)<br>• `n e w est</w>` (6)<br>• `w i d est</w>` (3) |
| **4** | `(l, o): 5 + 2 = 7`<br>`(o, w): 5 + 2 = 7`<br>`(n, e): 6`<br>`(e, w): 6` | `(l, o)` *(count: 7)* | `lo` | • `lo w </w>` (5)<br>• `lo w e r </w>` (2)<br>• `n e w est</w>` (6)<br>• `w i d est</w>` (3) |
| **5** | `(lo, w): 5 + 2 = 7`<br>`(w, </w>): 5`<br>`(n, e): 6` | `(lo, w)` *(count: 7)* | `low` | • `low </w>` (5)<br>• `low e r </w>` (2)<br>• `n e w est</w>` (6)<br>• `w i d est</w>` (3) |

---

## 3. Stopping Criteria & Hyperparameters

During tokenizer training, two parameters dictate when merging stops:

| Parameter | Type | Primary Role |
|---|---|---|
| **Target Vocabulary Size ($V$)** | Hard Budget | **Primary Driver.** Controls total parameters in the embedding matrix ($V \times d_{\text{model}}$). Common sizes: 32,000 (LLaMA) to 100,000+ (GPT-4). |
| **Minimum Frequency Threshold ($f_{\text{min}}$)** | Safety Threshold | **Secondary Guardrail.** Prevents merging pairs that appear fewer than $f_{\text{min}}$ times (typically $f_{\text{min}} \ge 2$). |

### Tokenizer Training vs. Model Pretraining Dynamics

* Tokenizers are trained on a **small representative subset** of text (e.g., 10 GB–50 GB), not the multi-trillion token pretraining corpus.
* A pair occurring only 2–5 times in the tokenizer sample will generally appear thousands of times across the full pretraining run, ensuring sufficient gradient updates for its embedding vector.
* In practice, the **vocabulary size budget $V$** is reached long before candidate pair counts drop to low frequencies like $f_{\text{min}} = 2$.

---

## 4. Inference: Encoding New Text

When processing incoming text at inference time:

1. Text is split into initial characters/bytes.
2. Learned merge rules are applied in the **exact chronological order** they were discovered during training.
3. Once no more merge rules apply, the remaining symbols are converted into their respective integer token IDs.

### Example Tokenization at Test Time

| Input Word | Characters | Applied Merges | Resulting Token IDs |
|---|---|---|---|
| `lowest` | `l o w e s t </w>` | `(e, s)` $\rightarrow$ `es`<br>`(es, t)` $\rightarrow$ `est`<br>`(est, </w>)` $\rightarrow$ `est</w>`<br>`(l, o)` $\rightarrow$ `lo`<br>`(lo, w)` $\rightarrow$ `low` | `['low', 'est</w>']` |
| `newer` | `n e w e r </w>` | No learned rules match `(e, r)` or `(n, e)` | `['n', 'e', 'w', 'e', 'r', '</w>']` |

---

## 5. Modern Byte-Level BPE (BBPE)

Modern architectures (GPT-2, GPT-4, LLaMA) refine standard BPE into **Byte-Level BPE**:

1. **UTF-8 Byte Base:** The base vocabulary starts with 256 individual byte values rather than Unicode characters. Every possible Unicode string (including emojis, code, and diverse alphabets) can be represented with zero out-of-vocabulary (`[UNK]`) tokens.
2. **Regex Pre-tokenization:** Text is partitioned using regular expressions before BPE merges are calculated. This prevents subword tokens from accidentally merging across spaces, punctuation, or syntactic boundaries (e.g., keeping `'t` or `n't` separate from surrounding words).

---

## 6. Architecture Integration: Feeding Layer 1

Once BPE converts input text into a sequence of token IDs $[t_1, t_2, \dots, t_N]$:

1. **Embedding Matrix Lookup:** Each ID $t_i$ indexes a row in the embedding table $W_e \in \mathbb{R}^{V \times d_{\text{model}}}$.
2. **Position Encoding:** Positional vectors (learned or RoPE) are combined with token embeddings.
3. **Layer 1 Input:** The resulting sequence of hidden vectors $X_0 \in \mathbb{R}^{N \times d_{\text{model}}}$ enters the first Transformer block for LayerNorm, Multi-Head Attention, and Feed-Forward processing.
