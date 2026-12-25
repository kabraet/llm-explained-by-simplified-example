# How LLMs Process Text: A First-Principles Guide to Step 1 (Tokenization, Embeddings & Position)

When you feed a sentence like **"I'm going home to prepare for dinner."** into a Large Language Model (LLM) during training, the model’s ultimate goal is **autoregressive next-token prediction**: reading the sequence of words so far and learning to predict the subsequent token.

However, a neural network is simply a giant calculator that multiplies matrices of numbers. It has no native concept of letters, words, grammar, or word order. Before the network can learn anything, the text must pass through **Step 1: Tokenization, Embedding, and Positional Encoding**.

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

## Part 5: Turning Token IDs into Vectors (The Embedding Lookup) 🖥️

Once our sentence is converted into Token IDs—say, `8140` for `" dinner"`—the model cannot do math on the number `8140` directly (token `8140` is not "twice as much" as token `4070`).

Instead, every Token ID owns a specific row in a giant lookup table called the **Embedding Matrix ($W_e$)**. In an 8-billion-parameter model, each row is a list of **4,096 decimal numbers** (a vector) that represents the nuanced characteristics of that word.

```
Row Index (Token ID)      4,096-Dimensional Vector in GPU Memory
┌─────────┬─────────────────────────────────────────────────────────────┐
│   40    │ [ -0.051,  +0.120,  +0.008,  ...,  -0.033,  +0.071 ]        │ ("I")
│  1363   │ [ +0.089,  -0.014,  +0.067,  ...,  +0.002,  -0.045 ]        │ (" home")
│  8140   │ [ -0.003,  +0.044,  -0.091,  ...,  +0.081,  +0.011 ]        │ (" dinner")
└─────────┴─────────────────────────────────────────────────────────────┘
```

### Theory vs. Practice: The One-Hot Vector Myth

In academic textbooks, fetching row `8140` is written as multiplying a **one-hot vector** (a list of 128,000 zeros with a single `1` at position 8140) against the Embedding Matrix.
* **Why textbooks write it that way:** Multiplying matrices is a standard calculus operation, which proves mathematically that errors can flow backward (backpropagation) during training to update that specific row.
* **What the computer actually does:** Multiplying by 127,999 zeros would be a massive waste of electricity. In reality, the GPU just uses a **memory pointer**: it jumps straight to row `8140` in memory and copies those 4,096 numbers instantly. Zero math operations are used.

---

## Part 6: The Word Order Problem & Why Plain Integers Fail 💥

After looking up the vectors for `"I'm going home to prepare for dinner."`, we hit a roadblock: **the Transformer processes all words in parallel as a bag of vectors.** Without position markers, *"I'm going home to prepare for dinner"* looks identical to *"Dinner prepare to going home for I'm."*

### The Obvious Question: Why not just attach a plain integer ($0, 1, 2, 3\dots$) to each word?
Using a complex system of trigonometric rotations sounds like massive over-engineering. Why can't we just use plain integers or a simple sliding window?

1. **Raw Integers Blow Up the Math:** Inside a neural network, word vectors are carefully kept small (between `-1.0` and `+1.0`). If you inject the number `8000` at the 8,000th word, that giant number completely drowns out the meaning of the word and breaks the network's probability math (causing gradients to drop to zero).
2. **Fractions Change with Document Length:** If you divide the position by the document length (so positions stay between `0.0` and `1.0`), the distance between two adjacent words is `0.1` in a 10-word sentence, but `0.0001` in a 10,000-word contract. The model can no longer learn consistent rules of grammar.
3. **Why Shifting Sliding-Window Numbers Break GPU Speed:** When an LLM generates an answer one word at a time, it saves the computed vectors of all previous words in memory (the **KV Cache**) so it doesn't have to recalculate them. If a word's position number changed every time a new word arrived (like counting backwards from the end of a sliding window), the entire cached history would become invalid on every single word, slowing generation down by 1,000×.

---

## Part 7: Where Position is Injected — The Core "Backbone" is Unchanged! 🛑

One of the most subtle, commonly confused points in modern Transformer architecture is **where** position tracking actually occurs.

**Crucial Clarification: RoPE does NOT permanently modify the main input vectors entering Step 2!**

In earlier models like GPT-2 or the original 2017 Transformer, position **did** permanently overwrite the vector before Layer 1 by adding vectors: $\mathbf{x}_{	ext{final}} = \mathbf{x}_{	ext{token}} + \mathbf{p}_{	ext{pos}}$.

With RoPE, however, the raw embedding vector $\mathbf{x}_m$ enters the Transformer **completely un-rotated**. The rotation is applied only as a **temporary mathematical transform on Queries and Keys inside the attention calculation itself.**

### The Three Vectors: Query, Key, and Value 🎯

Inside the attention block, the token vector $\mathbf{x}_m$ is multiplied by three separate weight matrices to create three distinct specialized vectors:

| Vector | Role | Is RoPE Applied? | Why? |
|:---|:---|:---|:---|
| **Query ($\mathbf{q}_m$)** | "What information am I looking for?" | **Yes** ($\mathbf{q}_{	ext{rot}}$) | Needs to know its own position ($m$) to calculate distance offsets $(m - n)$. |
| **Key ($\mathbf{k}_n$)** | "What information do I contain?" | **Yes** ($\mathbf{k}_{	ext{rot}}$) | Needs to know its own position ($n$) to compare against the Query's position. |
| **Value ($\mathbf{v}_n$)** | "The actual content/payload to pass forward." | **NO (Never rotated)** | Preserves the pure semantic meaning of the word without geometric distortion. |

### Why the Distinction Matters 💡

If we permanently rotated the token's main vector (the residual stream vector):
1. **Value Contamination:** The Value vector $\mathbf{v}$ carries the actual factual information up to the next layer. If it were rotated, its coordinates would be warped by an angle, corrupting the semantic data passed to subsequent layers.
2. **Residual Stream Disruption:** The Transformer relies on a "highway" called the **residual connection** ($\mathbf{x} + 	ext{Layer}(\mathbf{x})$). Adding a rotated vector back into an un-rotated vector across 32 layers would scramble the representation into noise.
3. **Repeated Layer Adaptation:** In a 32-layer model like Llama, RoPE is applied **at every single layer independently**. Each layer projects a fresh Query and Key, applies the exact same rotation for position $m$, computes the attention scores, and then discards the rotated Query and Key.

---

## Part 8: How Rotary Position Embeddings (RoPE) Actually Work 🔄

To solve all three problems at once, modern LLMs use **Rotary Position Embeddings (RoPE)**.

Instead of adding a number to the vector, RoPE treats pairs of numbers in the Query and Key vectors as **2D coordinates $(x, y)$—like the hand of a clock—and rotates them by an angle.**

```
Position m = 0 ("I"):        ► (Pointing at 3 o'clock — 0° rotation)
Position m = 1 ("'m"):       ↗ (Rotated by 1 step of θ)
Position m = 2 (" going"):   ↑ (Rotated by 2 steps of θ)
```

### Why Rotation is Mathematically Special
1. **The Vector Never Grows or Shrinks:** Rotating a clock hand changes its direction, not its length. Whether you are at word 5 or word 50,000, the numbers stay cleanly between `-1.0` and `+1.0`.
2. **Cache-Friendly Relative Distance:** Word #5 gets rotated by $5	heta$ and cached permanently in the KV Cache. Word #7 gets rotated by $7	heta$. When the attention layer compares them using a dot product, only the **angle difference between them** matters:
   $$7	heta - 5	heta = (7 - 5)	heta = 2	heta$$
   The absolute numbers cancel out! The model sees that the words are **2 steps apart**, without ever invalidating its memory cache.

### Multiple Frequencies: Like Digits in a Multi-Digit Number
If you only had one clock hand, it would wrap around after $360^\circ$ and repeat itself. So RoPE splits a Query/Key vector into **64 pairs of coordinates** (for a standard 128-dimensional head), each acting as a gear turning at a different speed:
* **Fast Gears (like the "Ones" digit):** Spin rapidly on every word to track immediate neighbors (adjective $	o$ noun).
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

In actual CUDA code (like FlashAttention), this is done without building full rotation matrices. It uses a clean element-wise vector trick called `apply_rotary_emb` simultaneously across all heads in a single, parallel clock cycle.

---

## Part 9: Worked Example with Real Numbers 🧮

Let's see our sentence go through Step 1 and the Query/Key rotation using a simplified **4-number vector** per word, split into two 2D dials:
* **Pair 1 (Fast Dial):** Rotates by $1.0	ext{ radian}$ ($pprox 57.3^\circ$) per word step.
* **Pair 2 (Slow Dial):** Rotates by $0.1	ext{ radian}$ ($pprox 5.7^\circ$) per word step.

**The Rotation Formula for any 2D pair $(x, y)$ at angle $lpha = m \cdot 	heta$:**
$$x_{	ext{new}} = x \cos(lpha) - y \sin(lpha)$$
$$y_{	ext{new}} = x \sin(lpha) + y \cos(lpha)$$

| Position ($m$) | Token | Raw Vector Looked Up from Table | Pair 1: Fast Dial ($lpha = m 	imes 1.0$) | Pair 2: Slow Dial ($lpha = m 	imes 0.1$) | Final Vector Sent to Step 2 |
|:---|:---|:---|:---|:---|:---|
| **$m = 0$** | `"I"` | $[1.00, \; 0.00, \; 1.00, \; 0.00]$ | $(+1.000, \; +0.000)$ | $(+1.000, \; +0.000)$ | $[1.000, \; 0.000, \; 1.000, \; 0.000]$ |
| **$m = 1$** | `"'m"` | $[0.80, \; 0.20, \; 0.50, \; 0.50]$ | $(+0.264, \; +0.781)$ | $(+0.448, \; +0.548)$ | $[0.264, \; 0.781, \; 0.448, \; 0.548]$ |
| **$m = 2$** | `" going"` | $[0.50, \; 0.50, \; 0.20, \; 0.80]$ | $(-0.663, \; +0.244)$ | $(+0.038, \; +0.823)$ | $[-0.663, \; 0.244, \; 0.038, \; 0.823]$ |
| **$m = 3$** | `" home"` | $[0.20, \; 0.90, \; 0.70, \; 0.10]$ | $(-0.707, \; -0.605)$ | $(+0.646, \; +0.304)$ | $[-0.707, \; -0.605, \; 0.646, \; 0.304]$ |
| **$m = 5$** | `" prepare"` | $[0.70, \; 0.10, \; 0.80, \; 0.20]$ | $(+0.252, \; -0.655)$ | $(+0.608, \; +0.569)$ | $[0.252, \; -0.655, \; 0.608, \; 0.569]$ |
| **$m = 7$** | `" dinner"` | $[0.90, \; 0.10, \; 0.60, \; 0.30]$ | $(+0.613, \; +0.666)$ | $(+0.266, \; +0.616)$ | $[0.613, \; 0.666, \; 0.266, \; 0.616]$ |

---

## Part 10: An Architectural Critique — Mixing Distance with Meaning 🧠

Looking deeply at how Transformers handle position reveals a fundamental quirk of modern AI: **Transformers have no separate RAM or variable memory.**

In a traditional computer program, if you define a variable (`user_name = "Alice"`) or track a character in a novel, that fact is stored in a dedicated memory slot. It has nothing to do with "word distance."

Because an LLM pushes everything through a single uniform stream of vectors:
1. **Some attention heads use high-frequency gears** to enforce local grammar (ignoring distant words, acting like a strict sliding window).
2. **Other attention heads use ultra-slow gears** to reach 10,000 words back and retrieve an assigned variable or character trait without a distance penalty.

While this uniform design lets LLMs learn effortlessly from raw text, blending meaning and position into the exact same vector space is why LLMs can occasionally suffer from **entity smearing** (confusing two characters' traits in a long book) or fail to overwrite an old variable when its state changes later in the conversation.
