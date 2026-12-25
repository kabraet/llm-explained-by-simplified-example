# How LLMs Process Text: A First-Principles Guide to Step 1 & Layer 0 (Tokenization and Static Embeddings)

When you feed a sentence like **"I'm going home to prepare for dinner."** into a Large Language Model (LLM) during training, the model’s ultimate goal is **autoregressive next-token prediction**: reading the sequence of words so far and learning to predict the subsequent token.

However, a neural network is simply a giant calculator that multiplies matrices of numbers. It has no native concept of letters, words, grammar, or word order. Before any dynamic processing can occur, the raw text must pass through **Step 1 / Layer 0: Tokenization and Static Embedding Lookup**. 

*Crucial Architecture Note: At this initial input stage (Layer 0), **Rotary Position Embeddings (RoPE) are simply not applied.** Position tracking is a temporary, dynamic operation that occurs inside the active Transformer Attention layers (Layer 1 and beyond), keeping the raw input representations completely clean and static.*

---

## Part 1: Breaking Text into Pieces (Tokenization) 🧩

### Why doesn't the model just go word by word?
If you look at how an LLM splits our example sentence, you see:
`["I", "'m", " going", " home", " to", " prepare", " for", " dinner", "."]`

At first glance, it looks like the model simply splits text on every word. **That is an illusion caused by choosing short, everyday English words.**

Before an LLM is ever trained, engineers run a statistical compression algorithm (usually **Byte-Pair Encoding**, or BPE) over a massive text dataset. This algorithm starts with individual letters and bytes, and repeatedly merges the most frequently occurring character sequences until it builds a fixed dictionary—called a **Vocabulary ($V$)**—of typically $32{,}000$ to $128{,}000+$ entries.

Each entry in that dictionary is permanently assigned a unique integer called a **Token ID**.

| Word Type | Example | How the Tokenizer Splits It | Why It Happens |
|:---|:---|:---|:---|
| **Common words** | `" dinner"` | `[" dinner"]` *(1 token, ID 8140)* | Appears millions of times in training data; earns its own dedicated Token ID. |
| **Inflected words** | `" preparing"` | `[" prepar", "ing"]` *(2 tokens)* | Splitting the root from the suffix lets the model share knowledge across *prepare*, *prepared*, and *preparing*. |
| **Rare / Long words** | `" gastronomical"` | `[" gastro", "nom", "ical"]` *(3 tokens)* | Rare words are built like Lego bricks out of common syllables so the model never hits an "unknown word" error. |

---

## Part 2: Choosing the Right Vocabulary Size ⚖️

Since the vocabulary is frozen before training starts, engineers must choose how many tokens ($V$) to allow in the dictionary. This is a balancing act between **sequence compression** and **model memory**.

| If the Vocabulary is Too Small (e.g., 10,000) | If the Vocabulary is Too Large (e.g., 500,000) |
|:---|:---|
| **Sequence Bloat:** Words shatter into tiny 2-letter fragments. A 500-word essay becomes 1,500 tokens long. Because the model’s compute cost grows rapidly with sequence length, both training and generation become slow and expensive. | **The Rare Token Deficit:** Hundreds of thousands of rare words get their own Token ID, but only show up a handful of times in the training data. The model never sees them enough to learn what they mean, wasting gigabytes of memory on "dead" dictionary entries. |

* **For English alone:** **$32{,}000$ to $50{,}000$ tokens** is the sweet spot.
* **For Latin-script languages combined (English, Dutch, German, Spanish, French, etc.):** Even though they share the same alphabet, Germanic languages glue words together (*gezondheidszorgstelsel*) and Romance languages have dozens of verb endings (*hablo, hablamos, hablaron*). To prevent non-English sentences from shattering into tiny pieces, a shared Latin-script vocabulary needs **$64{,}000$ to $128{,}000$ tokens**.

---

## Part 3: What Happens When One Token Means Different Things in Different Languages? 🌍

Take the token `" die"`. In English, it means to pass away. In German, it means *"the"*. In Dutch, it means *"that/those"*. Yet in a multilingual model, `" die"` has only **one single Token ID**. How does the model not get confused?

1. **At the starting line (Layer 0):** The token's initial representation is a blended statistical average of all its meanings across English, German, and Dutch. By itself, it does not know which language is being spoken.
2. **In the upper layers (Self-Attention):** As soon as the model sees surrounding words (like *"die Katze"* vs. *"die mensen"*), the attention mechanism pulls the token's vector toward the specific geometric neighborhood reserved for German or Dutch. Context resolves the ambiguity dynamically.

---

## Part 4: Real-World Energy & Domain Trade-offs (The Dutch Case Study) ⚡

Because non-English words often get split into more pieces by global models, running a global LLM in Dutch wastes energy. Every extra token requires the graphics card (GPU) to stream billions of model weights from memory.

| Strategy | Training Power Savings | Inference (Usage) Power Savings | Practical Viability |
|:---|:---|:---|:---|
| **1. Train a Pure Dutch Model from Scratch** | **97% – 99% savings** *(Dutch web text is 100× smaller than global web text)* | **35% – 70% savings** *(35% fewer tokens generated per Dutch sentence + smaller model)* | **Poor for complex work.** Most of the world's math, logic, code, and science is written in English. A pure Dutch model lacks deep deductive reasoning. |
| **2. Continual Pre-Training (CPT) + Adapted Dutch Tokenizer** | **>99.5% savings** *(Starts with a smart global model and trains on 15B Dutch tokens)* | **25% – 35% savings** *(Upgraded tokenizer outputs whole Dutch words in fewer steps)* | **The Industry Gold Standard.** Retains world-class English logic and reasoning while speaking compact, energy-efficient Dutch. |

**Why a "From-Scratch" Dutch Model Fails for Dutch Lawyers:**
It is tempting to think a pure Dutch model is ideal for Dutch law. In reality, legal work is heavy **deductive logic** (applying statutory rules to complex facts) and frequently involves EU directives and English commercial contracts. Furthermore, all Dutch laws and court rulings combined total only ~3 to 5 billion tokens—far too small to train a smart model from scratch. Legal AI requires a **large reasoning model + Dutch domain adaptation + a search database (RAG)** over verified laws.

---

## Part 5: Layer 0 — Turning Token IDs into Vectors (The Embedding Lookup) 🖥️

Once our sentence is converted into Token IDs—say, `8140` for `" dinner"`—the model cannot do math on the number `8140` directly (token `8140` is not "twice as much" as token `4070`).

Instead, every Token ID owns a specific row in a giant lookup table called the **Embedding Matrix ($W_e$)**. In an 8-billion-parameter model, each row is a list of **4,096 decimal numbers** (a vector) that represents the nuanced, context-free characteristics of that word.

### How These Vectors Learn Meaning 🎯

It is important to realize that **at the start of a training cycle, these vectors have no semantic meaning yet.** 
* **At Initialization:** The embedding matrix $W_e$ is filled entirely with small, random decimal numbers (usually Gaussian noise). At this point, the vector for `" dinner"` has zero statistical relationship to food or prepare—conceptually, the model starts with a blank slate.
* **During Pre-Training:** Every time the model processes text during training, it generates predictions and calculates an error (loss). During the backward pass (backpropagation), calculus derivatives compute how to adjust the numbers to reduce that error. The optimizer (e.g., AdamW) then nudges the specific rows of the embedding matrix.
* **At Convergence:** Over billions of training tokens, words used in similar contexts (like `"dinner"`, `"lunch"`, and `"meal"`) have their row vectors slowly nudged in similar geometric directions in this 4,096-dimensional space, gradually building the rich, pre-existing semantic dictionary we use at inference.

```
Row Index (Token ID)      4,096-Dimensional Vector in GPU Memory (Layer 0)
┌─────────┬─────────────────────────────────────────────────────────────┐
│   40    │ [ -0.051,  +0.120,  +0.008,  ...,  -0.033,  +0.071 ]        │ ("I")
│  1363   │ [ +0.089,  -0.014,  +0.067,  ...,  +0.002,  -0.045 ]        │ (" home")
│  8140   │ [ -0.003,  +0.044,  -0.091,  ...,  +0.081,  +0.011 ]        │ (" dinner")
└─────────┴─────────────────────────────────────────────────────────────┘
```

At this stage, the vectors represent **pure context-free semantics** and contain **zero positional information**.

### Theory vs. Practice: The One-Hot Vector Myth

In academic textbooks, fetching row `8140` is written as multiplying a **one-hot vector** (a list of 128,000 zeros with a single `1` at position 8140) against the Embedding Matrix.
* **Why textbooks write it that way:** Multiplying matrices is a standard calculus operation, which proves mathematically that errors can flow backward (backpropagation) during training to update that specific row.
* **What the computer actually does:** Multiplying by 127,999 zeros would be a massive waste of electricity. In reality, the GPU just uses a **memory pointer**: it jumps straight to row `8140` in memory and copies those 4,096 numbers instantly. Zero math operations are used.

---

## Part 6: Transitioning to the Active Transformer Layers (Layer 1 and Beyond) 💥

Once the raw static vectors are retrieved, they leave the passive input stage (Layer 0) and are fed into the active processing blocks of the network. 

Without position markers, the Transformer’s attention mechanism processes all words in parallel as a bag of vectors. The model has no way of knowing if *"I'm going home to prepare for dinner"* is different from *"Dinner prepare to going home for I'm."*

### Why Plain Position Integers ($0, 1, 2, \dots$) Fail:
1. **Raw Integers Blow Up the Math:** Inside a neural network, word vectors are kept small (between `-1.0` and `+1.0`). If you add the number `8000` at the 8,000th word, that giant number completely drowns out the semantic meaning of the word and breaks the network's probability math (causing gradients to drop to zero).
2. **Fractions Change with Document Length:** If you divide the position by the document length (so positions stay between `0.0` and `1.0`), the distance between two adjacent words is `0.1` in a 10-word sentence, but `0.0001` in a 10,000-word contract. The model can no longer learn consistent rules of grammar.
3. **Shifting Sliding-Window Numbers Break GPU Speed:** When an LLM generates an answer one word at a time, it saves the computed vectors of all previous words in memory (the **KV Cache**) so it doesn't have to recalculate them. If a word's position number changed every time a new word arrived (like counting backwards from the end of a sliding window), the entire cached history would become invalid on every single word, slowing generation down by 1,000×.

---

## Part 7: Where Position is Actually Injected — Inside Attention! 🛑

To solve these problems, modern LLMs use **Rotary Position Embeddings (RoPE)**.

**Crucial Clarification: RoPE is NOT a permanent addition to the model's core vector.**

Instead of permanently altering the input vectors, RoPE is applied as a **temporary mathematical transform on Queries and Keys inside the attention layers.**

### The Three Vectors: Query, Key, and Value 🎯

Inside the attention block, the Layer 0 static vector $\mathbf{x}_m$ is multiplied by three separate weight matrices to create three distinct specialized vectors:

| Vector | Role | Is RoPE Applied? | Why? |
|:---|:---|:---|:---|
| **Query ($\mathbf{q}_m$)** | "What information am I looking for?" | **Yes** ($\mathbf{q}_{\text{rot}}$) | Needs to know its own position ($m$) to calculate distance offsets $(m - n)$. |
| **Key ($\mathbf{k}_n$)** | "What information do I contain?" | **Yes** ($\mathbf{k}_{\text{rot}}$) | Needs to know its own position ($n$) to compare against the Query's position. |
| **Value ($\mathbf{v}_n$)** | "The actual content/payload to pass forward." | **NO (Never rotated)** | Preserves the pure semantic meaning of the word without geometric distortion. |

### Why This Temporary Projection Matters 💡

If we permanently rotated the token's main vector (the residual stream vector):
1. **Value Contamination:** The Value vector $\mathbf{v}$ carries the actual factual information up to the next layer. If it were rotated, its coordinates would be warped by an angle, corrupting the semantic data passed to subsequent layers.
2. **Residual Stream Disruption:** The Transformer relies on a "highway" called the **residual connection** ($\mathbf{x} + \text{Layer}(\mathbf{x})$). Adding a rotated vector back into an un-rotated vector across 32 layers would scramble the representation into noise.
3. **Repeated Layer Adaptation:** In a 32-layer model like Llama, RoPE is applied **at every single layer independently**. Each layer projects a fresh Query and Key, applies the exact same rotation for position $m$, computes the attention scores, and then discards the rotated Query and Key.

---

## Part 8: How Rotary Position Embeddings (RoPE) Work 🔄

RoPE treats pairs of numbers in the Query and Key vectors as **2D coordinates $(x, y)$—like the hand of a clock—and rotates them by an angle.**

```
Position m = 0 ("I"):        ► (Pointing at 3 o'clock — 0° rotation)
Position m = 1 ("'m"):       ↗ (Rotated by 1 step of θ)
Position m = 2 (" going"):   ↑ (Rotated by 2 steps of θ)
```

### Why Rotation is Mathematically Special
1. **The Vector Never Grows or Shrinks:** Rotating a clock hand changes its direction, not its length. Whether you are at word 5 or word 50,000, the numbers stay cleanly between `-1.0` and `+1.0`.
2. **Cache-Friendly Relative Distance:** Word #5 gets rotated by $5\theta$ and cached permanently in the KV Cache. Word #7 gets rotated by $7\theta$. When the attention layer compares them using a dot product, only the **angle difference between them** matters:
   $$7\theta - 5\theta = (7 - 5)\theta = 2\theta$$
   The absolute numbers cancel out! The model sees that the words are **2 steps apart**, without ever invalidating its memory cache.

### Multiple Frequencies: Like Digits in a Multi-Digit Number
If you only had one clock hand, it would wrap around after $360^\circ$ and repeat itself. So RoPE splits a Query/Key vector into **64 pairs of coordinates** (for a standard 128-dimensional head), each acting as a gear turning at a different speed:
* **Fast Gears (like the "Ones" digit):** Spin rapidly on every word to track immediate neighbors (adjective $\to$ noun).
* **Medium Gears (like the "Hundreds" digit):** Turn slowly across sentences and paragraphs.
* **Ultra-Slow Gears (like the "Millions" digit):** Barely move over 100,000 words, ensuring no two positions in a book ever collide.

The implementation simply takes each pair of numbers, spins them in 2D, and packs them right back into their original slots:

```
Original Query/Key Vector:   [   q0,    q1,   │   q2,    q3   ]
                                 │      │         │      │
                             (Pair 1: Fast)   (Pair 2: Slow)
                                 │      │         │      │
                                 ▼      ▼         ▼      ▼
                              [ 2D Rotation ]   [ 2D Rotation ]
                               (by m * 1.0)      (by m * 0.1)
                                 │      │         │      │
                                 ▼      ▼         ▼      ▼
Rotated Query/Key Vector:    [  q0',   q1',   │  q2',   q3'   ]
```

---

## Part 9: The GPU Optimization — Precomputing the RoPE Cache ⚡

Trigonometric functions like $\sin()$ and $\cos()$ are extremely expensive to calculate dynamically on a processor. Computing these transcendental functions on the fly for every single token, across 32 layers and 32 heads, would bottleneck the GPU.

Instead, modern engines use **Precomputation**. When the model boots up, it calculates a static 2D lookup table in GPU High-Bandwidth Memory (VRAM) called the **RoPE Cache**:

$$\text{cos-cache} \in \mathbb{R}^{\text{Max-Seq-Len} \times d_{\text{head}}}$$
$$\text{sin-cache} \in \mathbb{R}^{\text{Max-Seq-Len} \times d_{\text{head}}}$$

### What the RoPE Cache Table Looks Like in Memory 🗄️

For a head dimension $d_{\text{head}} = 128$, the table holds 128 precomputed values (64 duplicated cosine/sine values) for every possible position $m$ up to the context window limit (e.g., 8,192):

```
Position (Row m)          Columns: 128 precomputed values per position
                     Pair 0 (θ₀)           Pair 1 (θ₁)           Pair 63 (θ₆₃)
                  ┌─────────────────┬─────────────────┬───┬─────────────────┐
Row 0   (Token 0) │ cos(0),  cos(0) │ cos(0),  cos(0) │...│ cos(0),  cos(0) │
Row 1   (Token 1) │ cos(θ₀), cos(θ₀)│ cos(θ₁), cos(θ₁)│...│ cos(θ₆₃),cos(θ₆₃)│
  ...             │       ...       │       ...       │...│       ...       │
Row 542 (Tok 542) │ cos(542·θ₀),... │ cos(542·θ₁),... │...│ cos(542·θ₆₃),...│
  ...             │       ...       │       ...       │...│       ...       │
Row 8191          │ cos(8191·θ₀),...│ cos(8191·θ₁),...│...│ cos(8191·θ₆₃),..│
                  └─────────────────┴─────────────────┴───┴─────────────────┘
```

For an 8,192-token window, this cache takes up **only ~4 megabytes of VRAM**, yet completely eliminates runtime trigonometric math! 

### Why We Don't Precompute Rotated Vectors Directly 💥

A natural question arises: if positions are discrete, why do we store a table of **angles ($\cos, \sin$)** and calculate rotations at runtime, rather than pre-rotating the projected vectors? 

The reason comes down to two clear architectural facts:

1. **At Layers 2 through 32:** By Layer 2, the vectors are no longer static word embeddings. They are **dynamically rewritten** by the preceding attention layers based on the surrounding sentence context. Because these dynamic vectors do not exist until runtime, pre-rotating them in advance is mathematically impossible.
2. **At Layer 1 (No Performance Gain):** While Layer 1 inputs start as static dictionary embeddings, they must be projected through the head weight matrices ($W_q, W_k$) into individual attention heads first. Computing the 2D rotary transform on this 128-element projected vector takes **only 1 single register clock cycle** on the GPU using the precomputed angle sines and cosines. Since memory lookups are actually the primary bottleneck on hardware, precomputing and storing fully rotated coordinates offers absolutely zero speedup, while keeping the design clean and uniform across all layers.

---

## Part 10: The Vector Mathematics Behind `apply_rotary_emb` 💻

Let's look at the mathematical trick that translates 2D matrix rotations into simple, parallelized element-wise array operations.

The standard 2D rotation formula for coordinates $(x_0, x_1)$ rotated by angle $\alpha$ can be split into two separate parts:

$$\begin{pmatrix} x_0' \\ x_1' \end{pmatrix} = \begin{pmatrix} x_0 \cos\alpha - x_1 \sin\alpha \\ x_0 \sin\alpha + x_1 \cos\alpha \end{pmatrix} = \underbrace{\begin{pmatrix} x_0 \\ x_1 \end{pmatrix} \odot \cos\alpha}_{\text{Original vector} \times \cos} + \underbrace{\begin{pmatrix} -x_1 \\ x_0 \end{pmatrix} \odot \sin\alpha}_{\text{Rotated-by-90° vector} \times \sin}$$

When generalized across the entire 128-element Query/Key array, this is written as:
$$\mathbf{x}' = (\mathbf{x} \odot \cos\mathbf{\Theta}) + (\text{rotate-half}(\mathbf{x}) \odot \sin\mathbf{\Theta})$$

* **$\odot$** represents simple element-wise multiplication.
* **`rotate_half`** splits the vector in half, negates the second half, and swaps them: it maps $(a, b)$ to $(-b, a)$.

### The PyTorch Implementation
Here is the actual implementation used in production deep learning models like LLaMA, Mistral, and Hugging Face Transformers:

```python
import torch

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    # Splits the vector in half, flips the sign of the second half, and swaps their order
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [batch_size, num_heads, seq_len, head_dim]
    # cos: [seq_len, head_dim]
    # sin: [seq_len, head_dim]
    return (x * cos) + (rotate_half(x) * sin)
```

The GPU performs this element-wise vector operation across all 128 dimensions in parallel in **a single, branchless register clock cycle**, making it incredibly fast.

---

## Part 11: Worked Example: Transitioning from Layer 0 to Layer 1 🧮

![Rotary Position Embeddings (RoPE) Progressing Dials](rope_dials_diagram.png)

Let's see our sentence go through the transition from Layer 0 (static embeddings) to Layer 1 (Head-Rotated Query/Key vectors). We use a simplified **4-number vector** per word, split into two 2D dials:
* **Pair 1 (Fast Dial):** Rotates by $1.0\text{ radian}$ ($\approx 57.3^\circ$) per word step.
* **Pair 2 (Slow Dial):** Rotates by $0.1\text{ radian}$ ($\approx 5.7^\circ$) per word step.

**The Rotation Formula for any 2D pair $(x, y)$ at angle $\alpha = m \cdot \theta$:**
$$x_{\text{new}} = x \cos(\alpha) - y \sin(\alpha)$$
$$y_{\text{new}} = x \sin(\alpha) + y \cos(\alpha)$$

| Position ($m$) | Token | Raw Vector Looked Up from Table (Layer 0) | Pair 1: Fast Dial ($\alpha = m \times 1.0$) | Pair 2: Slow Dial ($\alpha = m \times 0.1$) | Final Vector Sent to Step 2 (Layer 1) |
|:---|:---|:---|:---|:---|:---|
| **$m = 0$** | `"I"` | $[1.00, \; 0.00, \; 1.00, \; 0.00]$ | $(+1.000, \; +0.000)$ | $(+1.000, \; +0.000)$ | $[1.000, \; 0.000, \; 1.000, \; 0.000]$ |
| **$m = 1$** | `"'m"` | $[0.80, \; 0.20, \; 0.50, \; 0.50]$ | $(+0.264, \; +0.781)$ | $(+0.448, \; +0.548)$ | $[0.264, \; 0.781, \; 0.448, \; 0.548]$ |
| **$m = 2$** | `" going"` | $[0.50, \; 0.50, \; 0.20, \; 0.80]$ | $(-0.663, \; +0.244)$ | $(+0.038, \; +0.823)$ | $[-0.663, \; 0.244, \; 0.038, \; 0.823]$ |
| **$m = 3$** | `" home"` | $[0.20, \; 0.90, \; 0.70, \; 0.10]$ | $(-0.707, \; -0.605)$ | $(+0.646, \; +0.304)$ | $[-0.707, \; -0.605, \; 0.646, \; 0.304]$ |
| **$m = 5$** | `" prepare"` | $[0.70, \; 0.10, \; 0.80, \; 0.20]$ | $(+0.252, \; -0.655)$ | $(+0.608, \; +0.569)$ | $[0.252, \; -0.655, \; 0.608, \; 0.569]$ |
| **$m = 7$** | `" dinner"` | $[0.90, \; 0.10, \; 0.60, \; 0.30]$ | $(+0.613, \; +0.666)$ | $(+0.266, \; +0.616)$ | $[0.613, \; 0.666, \; 0.266, \; 0.616]$ |

---

## Part 12: An Architectural Critique — Mixing Distance with Meaning 🧠

Looking deeply at how Transformers handle position reveals a fundamental quirk of modern AI: **Transformers have no separate RAM or variable memory.**

In a traditional computer program, if you define a variable (`user_name = "Alice"`) or track a character in a novel, that fact is stored in a dedicated memory slot. It has nothing to do with "word distance."

Because an LLM pushes everything through a single uniform stream of vectors:
1. **Some attention heads use high-frequency gears** to enforce local grammar (ignoring distant words, acting like a strict sliding window).
2. **Other attention heads use ultra-slow gears** to reach 10,000 words back and retrieve an assigned variable or character trait without a distance penalty.

While this uniform design lets LLMs learn effortlessly from raw text, blending meaning and position into the exact same vector space is why LLMs can occasionally suffer from **entity smearing** (confusing two characters' traits in a long book) or fail to overwrite an old variable when its state changes later in the conversation.
