# How LLMs Process Text: A First-Principles Guide to Layer 1 (The First Attention Block & Rotary Position Embeddings)

Following the passive input lookup at **Layer 0** (where raw text is tokenized and mapped to static, unpositioned vectors), the model steps into the dynamic processing engine of the Transformer: **Layer 1**.

At Layer 0, the word vectors possess rich, dictionary-like semantics but **zero concept of sentence order**. Without Layer 1, the model cannot distinguish between *"I'm going home to prepare for dinner."* and *"Dinner prepare to going home for I'm."* 

This guide explores Layer 1: how the model splits static word vectors into specialized seekers (**Queries**), directories (**Keys**), and payloads (**Values**), how **Rotary Position Embeddings (RoPE)** geometrically binds word order into their relationship, and how this is optimized in production systems.

---

## Part 1: Transitioning to the Active Transformer Layers (Layer 1 and Beyond) 💥

Once the raw static vectors are retrieved, they leave the passive input stage (Layer 0) and are fed into the active processing blocks of the network. 

Without position markers, the Transformer’s attention mechanism processes all words in parallel as a bag of vectors. The model has no way of knowing if *"I'm going home to prepare for dinner"* is different from *"Dinner prepare to going home for I'm."*

### Why Plain Position Integers ($0, 1, 2, \dots$) Fail:
1. **Raw Integers Blow Up the Math:** Inside a neural network, word vectors are kept small (between `-1.0` and `+1.0`). If you add the number `8000` at the 8,000th word, that giant number completely drowns out the semantic meaning of the word and breaks the network's probability math (causing gradients to drop to zero).
2. **Fractions Change with Document Length:** If you divide the position by the document length (so positions stay between `0.0` and `1.0`), the distance between two adjacent words is `0.1` in a 10-word sentence, but `0.0001` in a 10,000-word contract. The model can no longer learn consistent rules of grammar.
3. **Shifting Sliding-Window Numbers Break GPU Speed:** When an LLM generates an answer one word at a time, it saves the computed vectors of all previous words in memory (the **KV Cache**) so it doesn't have to recalculate them. If a word's position number changed every time a new word arrived (like counting backwards from the end of a sliding window), the entire cached history would become invalid on every single word, slowing generation down by 1,000×.

---

## Part 2: Where Position is Actually Injected — Inside Attention! 🛑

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

## Part 3: The Three Personas of a Word (Query, Key, and Value) 🎯

Before any positional rotation or similarity math takes place, Layer 1 splits each token's static input embedding ($\mathbf{x}$) into three distinct vectors. It does this by multiplying $\mathbf{x}$ by three specialized, learned weight matrices: **$W_Q$**, **$W_K$**, and **$W_V$**.

$$\mathbf{q} = \mathbf{x} \cdot W_Q \quad \text{(Query)}$$
$$\mathbf{k} = \mathbf{x} \cdot W_K \quad \text{(Key)}$$
$$\mathbf{v} = \mathbf{x} \cdot W_V \quad \text{(Value)}$$

These vectors act like an information retrieval system or a library search:

| Vector | Analogy | Concept | Role in Attention |
|:---|:---|:---|:---|
| **Query ($\mathbf{q}$)** | 🔎 Search bar | *"What information do I need from other words to understand my role?"* | Active seeker. Sent out by the token to scan other tokens' Keys. |
| **Key ($\mathbf{k}$)** | 🏷️ Index tag | *"What grammatical or semantic metadata tags do I describe?"* | Passive directory. Compared against incoming Queries to measure relevance. |
| **Value ($\mathbf{v}$)** | 📖 Book pages | *"What is my actual semantic payload of factual information?"* | Information carrier. Blended and passed up to update the model once a match is made. |

### Why One Vector Isn't Enough:
If a token only had one vector, it would be forced to search for related words using the exact same coordinates that define its own content. Separating them into three personas allows a word to have an active searching persona ($\mathbf{q}$), a passive descriptive persona ($\mathbf{k}$), and an untouched payload persona ($\mathbf{v}$).

### The Functional Synergy: How Q and K Work Together 🤝

While Q, K, and V are defined individually, **Query and Key act as a unified matchmaking engine.** 

Together, their job is to measure exactly how relevant a past token is to the current token for predicting what comes next. This relevance is determined by two factors:
1. **Semantic Relevance:** Do the meanings of the two tokens align? (e.g., does a seeking verb find its target noun?)
2. **Positional Relevance:** How far apart are they? (e.g., is the adjective immediately next to the noun?)

By multiplying the rotated Query of the current word with the rotated Keys of past words, the model calculates a mathematically precise "relevance score" that perfectly balances what the word means with where it sits in the sentence.

### 1. The Core Concept: Subspaces
Instead of projecting the main token vector $\mathbf{x}$ (of size $d_{\text{model}}$, e.g., 4096) into one giant Query and Key, we split the computational capacity. We project $\mathbf{x}$ into $h$ separate, smaller vector spaces (subspaces) of size $d_k$:

$$d_k = \frac{d_{\text{model}}}{h}$$

For example, in LLaMA-2-7B, the 4096-dimensional hidden vector is split across **32 parallel attention heads**, each processing a 128-dimensional subspace ($4096 / 32 = 128$). Each head has its own private set of projection matrices: 

$W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$ for $i = 1 \dots h$.

### 2. When and Where Does Specialization Begin? 🔍

A common point of confusion is whether heads are intentionally assigned their roles beforehand. They are not! 

There is a fundamental difference between how heads behave during the **training phase** versus the **inference phase**:

| Phase | State of the Heads | What is Actually Happening? |
|---|---|---|
| **Training (Initialization)** | **Random & Undifferentiated** | Weights ($W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$) start as random Gaussian noise. No head begins life as a dedicated "verb detector" or "pronoun resolver." |
| **Training (Optimization)** | **Symmetry Breaking** | Slight random differences in initial weights cause heads to follow different gradient trajectories. Each head naturally carves out a specialized niche to minimize loss. |
| **Inference (Post-Training)** | **Deterministic & Fixed Specialists** | The opposite of random. The learned weight matrices are completely frozen. Every head now acts as a reliable, permanent feature detector (e.g., Head 4 always tracks local grammar; Head 12 always resolves pronouns). |

> 📌 **Key Takeaway:** The "randomness" is strictly a starting condition of training. By the time you run inference with the model, that randomness is entirely gone—each head has crystallized into a dedicated, reproducible linguistic circuit.

#### The Physical Activation Point
Regardless of the phase, the head's specialization physically activates **the moment the input vector $\mathbf{x}$ is multiplied by that head's specific projection matrices ($W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$)**. This linear projection translates the general token embedding into that head's private, lower-dimensional subspace ($d_k$).

### 3. Structural Bias: The RoPE Spectrum Exception
While the semantic specialization is entirely learned, RoPE introduces a slight architectural bias. The multiple "frequencies" ($\theta$) of the rotary matrix are distributed across the dimension pairs of the head. Some heads or coordinate pairs are assigned **fast-rotating frequencies** (biasing them towards local, immediate syntax), while others get **slow-rotating frequencies** (biasing them to look thousands of tokens backward for long-range relationships). 

## Part 3.1: Multi-Head Attention — Running Multiple Lenses in Parallel 👓

In Part 3, we described a single Query, Key, and Value vector for our token. If a model only had one head, it would have to make a compromise. For example, if `"prepare"` has to look back, should it focus on the word immediately next to it for local grammar, or the noun five words back for semantic context? 

**Multi-Head Attention (MHA)** solves this by using multiple independent search engines (called "heads") in parallel.

Within any given head i, the projection matrices (W_Qⁱ, W_Kⁱ, W_Vⁱ) are shared across all token positions in the sequence. By mapping every token into the exact same specialized subspace, Head i ensures that Query and Key vectors share a unified coordinate system—allowing the dot product to compute meaningful cross-token compatibility

## Part 3.2: Clarifying the Terminology — Self-Attention, Multi-Head, and Model Architectures

Across transformer literature, terms like **Self-Attention**, **Multi-Head Attention (MHA)**, **Encoder**, and **Decoder** are frequently blended together. However, they describe three distinct, orthogonal design choices: **where the data comes from**, **how the vector is sliced**, and **which direction tokens are allowed to look**.

### 1. Sequence Origin: Self-Attention vs. Cross-Attention

The word **"Self"** specifies that Queries ($Q$), Keys ($K$), and Values ($V$) all originate from the **exact same token sequence**, rather than pulling context from a second, external sequence.

| Attention Mechanism | Source of Queries ($Q$) | Source of Keys ($K$) & Values ($V$) | Core Purpose |
|---|---|---|---|
| **Self-Attention** | Sequence $X$ (Current prompt/context) | **The same Sequence $X$** | Allows tokens within a single text stream to resolve internal relationships (e.g., matching a pronoun to its noun). |
| **Cross-Attention** | Sequence $Y$ (Target output text) | **External Sequence $X$** (Source input) | Allows a generated sequence to query a separate data source (e.g., translating French to English, or text querying image patches). |

### 2. Feature Slicing: Multi-Head Self-Attention (MHSA)

**Self-Attention** and **Multi-Head Attention** are not two separate sequential steps; they are combined into a single unified operation called **Multi-Head Self-Attention (MHSA)**.

| Dimension | Architectural Mechanism | Why It Matters |
|---|---|---|
| **Across Heads ($1 \dots H$)** | **Isolated Subspaces:** The model splits the embedding dimension ($d_{\text{model}}$) into multiple parallel heads ($d_k$). | Each head acts like an independent search engine specializing in a distinct linguistic feature (e.g., syntax, coreference, or semantic tone). |
| **Across Tokens ($1 \dots N$)** | **Shared Subspace Weights:** Within a single head $i$, the exact same projection matrices ($W_Q^i, W_K^i, W_V^i$) are applied to every token position. | Keeps Query and Key vectors in a unified coordinate system so their dot product ($q_a \cdot k_b$) measures true cross-token compatibility. |

### 3. Visibility Rules: Encoder vs. Decoder Architectures

Self-Attention is **not** exclusive to Encoder-only models. In fact, it is the foundational engine across all three major Transformer families. What changes between an Encoder and a Decoder is **Causal Masking** (whether a token is allowed to look at future tokens).

| Architecture Family | Uses Self-Attention? | Visibility Direction | Uses Cross-Attention? | Prominent Examples |
|---|---|---|---|---|
| **Encoder-Only** | **Yes** (Bidirectional MHSA) | **All-to-All:** Every token sees both past and future tokens simultaneously. | **No** | BERT, RoBERTa (Used for search & classification) |
| **Decoder-Only** | **Yes** (Causal / Masked MHSA) | **Left-to-Right Only:** Future tokens are masked out ($-\infty$) so token $t$ only sees tokens $1 \dots t$. | **No** | GPT-4, Llama, Claude, Gemini (Modern generative LLMs) |
| **Encoder-Decoder** | **Yes** (In both stacks) | **Hybrid:** Bidirectional in the Encoder; Causal (left-to-right) in the Decoder. | **Yes** (Bridge between stacks) | Original 2017 Transformer, T5, Whisper |

> **Summary Takeaway:** Modern generative LLMs are **Decoder-Only** models powered by **Causal Multi-Head Self-Attention**. Every token projects its Queries, Keys, and Values from the same single sequence, splits them across parallel subspace heads, and attends strictly to itself and preceding tokens.

---

## Part 4: Linear Projection — A Numerical 3D Toy Example 🧮

To see how an unpositioned Query is created, let's simplify a standard high-dimensional model down to just **3 dimensions** per vector and a **2-dimensional Query**.

Let the pre-normalized input embedding for **`"prepare"`** be:

$$\mathbf{x}_{\text{prepare}} = [0.8,   0.1,   0.9]$$

Where the coordinates represent:
* **$x_1 = 0.8$** (*"How much is this a verb?"* $\rightarrow$ High)
* **$x_2 = 0.1$** (*"How much is this a location?"* $\rightarrow$ Low)
* **$x_3 = 0.9$** (*"How much does this require a target noun/goal?"* $\rightarrow$ High)

Our trained Query matrix ($W_Q$) has stabilized into two specialized question columns:

$$W_Q = \begin{bmatrix} 0.1 & 0.7 \\\\ 0.9 & 0.1 \\\\ 0.2 & 0.8 \end{bmatrix}$$

Multiplying the input vector by the matrix columns ($\mathbf{q} = \mathbf{x} \cdot W_Q$):
* **$q_1$ (Column 1):** $(0.8 \times 0.1) + (0.1 \times 0.9) + (0.9 \times 0.2) = \mathbf{0.35}$ (Weak signal; `"prepare"` is not looking for a location)
* **$q_2$ (Column 2):** $(0.8 \times 0.7) + (0.1 \times 0.1) + (0.9 \times 0.8) = \mathbf{1.29}$ (Strong signal! `"prepare"` is actively looking for its target event/noun)

The resulting unrotated Query vector is:

$$\mathbf{q}_{\text{prepare}} = [0.35,   1.29]$$

We rotate Queries and Keys now so that when their dot product is calculated later in Part 10, the resulting score naturally reflects their relative positional distance.

---

## Part 5: Rotary Position Embeddings (RoPE) — Why We Rotate 🔄

Once $\mathbf{q}$ and $\mathbf{k}$ are generated, they still lack position. In traditional architectures (e.g., 2017 Transformer), position vectors were **added** to word vectors ($\mathbf{x} + \mathbf{p}$). This approach failed for several reasons:

1. **Vector Contamination:** Adding positional vectors directly to embeddings pollutes the semantic meaning of the words. The network had to allocate entire downstream layers just to untangle *"what the word means"* from *"where it was sitting"*.
2. **Mathematical Exploding:** Addition shifts vectors linearly in coordinate space, altering their magnitude. If the magnitude balloons, the softmax values saturate, causing gradients to drop to zero and halting learning.

**The RoPE Breakthrough:** Instead of addition, RoPE treats pairs of coordinates in $\mathbf{q}$ and $\mathbf{k}$ like hands on a clock and **rotates them geometrically**.

```
Traditional Addition:
(x, y) ───────── + p ─────────► (x + p_x, y + p_y)
[Pushes vector coordinates linearly; alters length and magnitude]

RoPE Geometric Rotation:
             (x_rot, y_rot)
                 ▲
                  \   angle θ
                   \ 
                    (x, y)
[Spins coordinates around the origin; length/magnitude remains 100% constant]
```

### Why RoPE is Applied only to Queries and Keys:
* **Query & Key handle matcking:** They must know positional offsets to calculate relative distance.
* **Value ($\mathbf{v}$) is never rotated:** The Value vector carries the raw semantic facts (e.g., the concept of *"dinner"* or *"home"*). If we rotated the Value vector, we would distort the word's fundamental meaning as it travels to subsequent layers.

---

## Part 6: How Rotary Position Embeddings (RoPE) Work 🔄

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
### Rotating 128 Dimensions: 64 Geometric Clocks ⏰

A 128-dimensional Query or Key vector is rotated by dividing it into **64 independent 2D coordinate pairs**:

$$\mathbf{v} = \underbrace{(d_0, d_1)}_{\text{Pair 0}}, \; \underbrace{(d_2, d_3)}_{\text{Pair 1}}, \; \dots, \; \underbrace{(d_{126}, d_{127})}_{\text{Pair 63}}$$

At token position $m$, each pair $i$ is multiplied by a $2 \times 2$ rotation matrix with angle $\alpha_i = m \cdot \theta_i$:

$$\begin{pmatrix} d'_{2i} \\ d'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} d_{2i} \\ d_{2i+1} \end{pmatrix}$$

#### The Multi-Frequency Gearbox
* **Fast Gears (Low $i$):** Pairs with high frequencies rotate rapidly, allowing attention heads to detect adjacent words and local syntax.
* **Slow Gears (High $i$):** Pairs with tiny frequencies rotate fractions of a degree, preserving long-range awareness across thousands of tokens.

### How $W_Q$ and $W_K$ Learn to "Play" the RoPE Frequencies 🎹

Think of RoPE as providing a fixed, 64-key piano keyboard ranging from high-pitched keys (fast-rotating local coordinates) to deep-bass keys (slow-rotating long-range coordinates). 

* **RoPE is Fixed:** The rotation frequencies $\theta_i$ are static mathematical constants; they do not update during training.
* **Projections are the Player:** The learned matrices $W_Q$ and $W_K$ determine **which keys get pressed and how loud (amplitude)** for a given word:
  * For local syntax heads, the projection matrices output large values in the early, fast-rotating dimensions.
  * For long-range tracking heads, the projection matrices route the bulk of the vector's energy into the late, slow-rotating dimensions.

Through gradient descent, the model naturally discovers the optimal mapping between semantic word features and the geometric frequencies of the positional canvas.

## The "Equalizer" Effect: How Learned Amplitudes Steer RoPE Frequencies 🎛️

A common question when studying Rotary Position Embeddings is:  
*If every attention head receives the exact same fixed frequencies ($\theta_0$ to $\theta_{63}$), how do different heads manage to specialize in completely different distances?*

The answer lies in **learned vector amplitude**. 

While RoPE frequencies are immutable geometric constants, the projection matrices ($W_Q$ and $W_K$) act as an **audio graphic equalizer**, turning the volume up or down on specific frequency bands to match the head's intended linguistic job.

---

### 1. The Mathematical Volume Knob 🧮

Recall that when calculating the attention score between token $m$ (Query) and token $n$ (Key), the total dot product is the sum across all 64 coordinate pairs:

$$\text{Score}(m, n) = \sum_{j=0}^{63} \underbrace{\|\mathbf{q}_{\text{pair } j}\| \cdot \|\mathbf{k}_{\text{pair } j}\|}_{\text{Learned Amplitude } (A_j)} \cdot \underbrace{\cos\big((m - n)\theta_j\big)}_{\text{Fixed RoPE Rotation}}$$

* **The Rotation Term $\cos((m - n)\theta_j)$:** Provides the rhythmic positional oscillation at frequency $\theta_j$.
* **The Amplitude Term $A_j$:** Represents how much numerical energy the projection matrices $W_Q$ and $W_K$ assign to pair $j$. If $A_j \approx 0$, that entire frequency dial is silenced.

---

### 2. How Specialization Emerges via Frequency Filtering 🔍

| Head Specialization | Target Distance | Amplitude Profile ($A_j$) | Behavioral Result |
|---|---|---|---|
| **Local Grammar & Syntax** | $1 - 3$ tokens | **High on early pairs ($j = 0 \dots 15$)**<br>Near-zero on late pairs | Sharp, rapid decay. Creates unmistakable contrast between adjacent positions ($n-1$ vs $n-2$) while suppressing distant noise. |
| **Clause & Phrase Structuring** | $10 - 50$ tokens | **High on middle pairs ($j = 16 \dots 45$)**<br>Dampened on extremes | Resonates smoothly across clauses without suffering from rapid local oscillations. |
| **Long-Range Entity & Topic Tracking** | Hundreds to thousands of tokens | **High on late pairs ($j = 46 \dots 63$)**<br>Silenced on early pairs | The score barely decays over large distances, allowing pure semantic matching across paragraphs. |

---

### 3. Key Takeaway 📌

> **RoPE provides the piano keys; $W_Q$ and $W_K$ decide which chords to strike.**  
> An attention head does not need a custom positional mechanism to specialize. By learning to project high magnitudes into fast-rotating dimensions and suppressing slow ones, a head naturally turns itself into a localized grammatical sensor.


---

## Part 7: The Vector Mathematics Behind `apply_rotary_emb` 💻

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

## Part 8: The GPU Optimization — Precomputing the RoPE Cache ⚡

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

## Part 9: The KV-Cache — Where Keys and Values Live Forever 💾

In real-world serving infrastructure (like vLLM or Hugging Face TGI), language models generate text **autoregressively** (one word at a time). 

To predict the next word at step $N$, the model must inspect the context of all past words. Recalculating $\mathbf{q}$, $\mathbf{k}$, and $\mathbf{v}$ vectors for every single past word on every step would waste massive GPU memory bandwidth.

To solve this, models use the **KV-Cache**:
1. **Keys ($\mathbf{k}$) and Values ($\mathbf{v}$) are computed once** when a word is first processed, and stored permanently in GPU High Bandwidth Memory (VRAM).
2. **Queries ($\mathbf{q}$) are discarded immediately** after their step is processed. A Query is only used to ask what *current* context is needed; it will never be queried by future words.

Because **RoPE applies position rotation directly to Keys once**, the rotated Keys ($\mathbf{k}_{\text{rot}}$) can be safely cached in VRAM and looked up later. As new words appear, the model never has to shift, recalculate, or alter past entries in the cache!

---
## Part 10: The Dot Product — From Rotated Vectors to Relevance Scores 🎯

At this point in the pipeline, every token has generated its Query, Key, and Value vectors, and RoPE has rotated the Queries and Keys to reflect their positions. 

Now comes the core matchmaking step: **calculating how much token $m$ cares about token $n$ using the inner dot product.**

---

### 1. What the Dot Product Actually Calculates 📐

The dot product multiplies matching coordinates of two equal-length vectors and sums them into a **single scalar number**:

$$\mathbf{q}_m \cdot \mathbf{k}_n = \mathbf{q}_m^T \mathbf{k}_n = \sum_{i=1}^{d_k} q_{m,i} k_{n,i}$$

Geometrically, this measures vector alignment:
$$\mathbf{q}_m^T \mathbf{k}_n = \|\mathbf{q}_m\| \|\mathbf{k}_n\| \cos(\phi)$$

* If two rotated vectors point in a similar direction ($\phi \approx 0^\circ$), the score is a **large positive number** (high relevance).
* If they are orthogonal ($\phi = 90^\circ$), the score is **zero** (irrelevant).
* Because RoPE was applied beforehand, this angle $\phi$ is already shifted by the relative distance $(m - n)\theta$.

---

### 2. Clearing the Notation: The Transpose ($T$) and Attention Matrix ($Q K^T$) 💡

* **Why the Transpose ($T$)?** In linear algebra, vectors default to vertical column vectors $[d \times 1]$. You cannot multiply $[d \times 1] \times [d \times 1]$. Transposing the Query to a horizontal row $[1 \times d]$ makes matrix multiplication valid:
  $$[1 \times d] \times [d \times 1] \longrightarrow [1 \times 1] \text{ (Scalar)}$$
* **The Full Sequence ($Q K^T$):** When scoring an entire prompt of $N$ tokens at once on the GPU, the Query matrix $[N \times d]$ multiplies the transposed Key matrix $[d \times N]$:
  $$[N \times d] \times [d \times N] \longrightarrow [N \times N]$$
  This produces the complete pairwise attention grid in a single parallel operation.

---

### 3. Scaling the Value Vector ($\mathbf{v}$) 🧩

A scalar score alone cannot update an embedding. The scalar serves as a volume slider for the token's **Value vector ($\mathbf{v}$)**:

$$\text{Context Contribution} = \text{Score} \times \mathbf{v}_n$$

In Part 11 and Part 12, we will trace these exact dot products and value scalings with concrete numbers!

## Part 11: Worked Example — Transitioning from Layer 0 to Layer 1 🧮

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

## Part 12: Step-by-Step Layer 1 Walkthrough (Numerical Example) 🔢

Let's trace **`" dinner"`** (position $m = 7$) as it gathers context in our example sentence:
`"I'm going home to prepare for dinner."`

For this hand-verifiable walkthrough, we'll use a **2D head dimension** ($d_{\text{head}} = 2$) and a rotation speed of **$\theta = 0.5 \text{ radians}$** per token step.

### 1. Input Embeddings ($\mathbf{x}_n$)
The four tokens we will watch are represented by these static Layer 0 inputs:
* **`" home"` ($n=3$):** $\mathbf{x}_3 = [0.20,   0.90]$
* **`" prepare"` ($n=5$):** $\mathbf{x}_5 = [0.80,   0.40]$
* **`" dinner"` ($n=7$):** $\mathbf{x}_7 = [0.90,   0.10]$
* **`"."` ($n=8$):** $\mathbf{x}_8 = [0.10,   0.10]$

### 2. Projecting Q, K, and V
Using our learned weight matrices, we project the tokens to get the Query for the active token (`" dinner"`) and the Keys/Values for all context tokens:
* **Query ($\mathbf{q}_7$):** $\mathbf{x}_7 \cdot W_Q = \mathbf{[0.90,   0.10]}$
* **Key (`" home"`):** $\mathbf{k}_3 = \mathbf{[0.34,   0.76]}$
* **Key (`" prepare"`):** $\mathbf{k}_5 = \mathbf{[0.72,   0.48]}$
* **Key (`" dinner"`):** $\mathbf{k}_7 = \mathbf{[0.74,   0.26]}$
* **Value (`" home"`):** $\mathbf{v}_3 = \mathbf{[0.10,   1.00]}$
* **Value (`" prepare"`):** $\mathbf{v}_5 = \mathbf{[0.40,   0.80]}$
* **Value (`" dinner"`):** $\mathbf{v}_7 = \mathbf{[0.45,   0.55]}$

### 3. Applying RoPE Rotation
We rotate the Queries and Keys by their position angles ($\alpha = p \times 0.5 \text{ rad}$):

* **Active Query ($\mathbf{q}_{7,\text{rot}}$) at Step 7 ($\alpha = 3.5 \text{ rad}$):**

$$x_{\text{rot}} = 0.90 \cos(3.5) - 0.10 \sin(3.5) = -0.808$$

$$y_{\text{rot}} = 0.90 \sin(3.5) + 0.10 \cos(3.5) = -0.409$$

$$\mathbf{q}_{7,\text{rot}} = \mathbf{[-0.808,   -0.409]}$$

* **Key ($\mathbf{k}_{3,\text{rot}}$) at Step 3 ($\alpha = 1.5 \text{ rad}$):** $\mathbf{k}_{3,\text{rot}} = \mathbf{[-0.734,   +0.393]}$
* **Key ($\mathbf{k}_{5,\text{rot}}$) at Step 5 ($\alpha = 2.5 \text{ rad}$):** $\mathbf{k}_{5,\text{rot}} = \mathbf{[-0.864,   +0.046]}$
* **Key ($\mathbf{k}_{7,\text{rot}}$) at Step 7 ($\alpha = 3.5 \text{ rad}$):** $\mathbf{k}_{7,\text{rot}} = \mathbf{[-0.602,   -0.503]}$

(Note: Value vectors $\mathbf{v}_3$, $\mathbf{v}_5$, and $\mathbf{v}_7$ bypass RoPE entirely, retaining their pristine semantic coordinates.)

### 4. Attention Dot Products & Causal Masking
We calculate the raw compatibility scores:

$$S = \mathbf{q}_{7,\text{rot}} \cdot \mathbf{k}_{n,\text{rot}}$$

divide by the head scale factor:

$$\sqrt{d_k} = \sqrt{2} \approx 1.414$$

and mask any future positions ($n > 7$):

* **`" home"` ($n=3$):** $(-0.808 \times -0.734) + (-0.409 \times 0.393) = 0.432 \quad \div 1.414 \rightarrow \quad \mathbf{+0.306}$ (Allowed)
* **`" prepare"` ($n=5$):** $(-0.808 \times -0.864) + (-0.409 \times 0.046) = 0.679 \quad \div 1.414 \rightarrow \quad \mathbf{+0.480}$ (Allowed)
* **`" dinner"` ($n=7$):** $(-0.808 \times -0.602) + (-0.409 \times -0.503) = 0.692 \quad \div 1.414 \rightarrow \quad \mathbf{+0.489}$ (Allowed)
* **`"."` ($n=8$):** Future token is causally masked out $\rightarrow$ $\mathbf{-\infty}$

### 5. Softmax Probability Conversion
We pass our scaled scores through the softmax equation ($\sum e^{s_j} = 4.605$):
* **`" home"` Softmax Weight:** $e^{0.306} / 4.605 = \mathbf{0.295}$ (29.5%)
* **`" prepare"` Softmax Weight:** $e^{0.480} / 4.605 = \mathbf{0.351}$ (35.1%)
* **`" dinner"` Softmax Weight:** $e^{0.489} / 4.605 = \mathbf{0.354}$ (35.4%)


### 6. Blending the Unrotated Values ($\mathbf{v}_n$)
We multiply each token's attention percentage by its unrotated Value vector and sum them up to produce the attention output ($\mathbf{z}_7$):

$$\mathbf{z}_7 = 0.295 \begin{bmatrix} 0.10 \\\\ 1.00 \end{bmatrix} + 0.351 \begin{bmatrix} 0.40 \\\\ 0.80 \end{bmatrix} + 0.354 \begin{bmatrix} 0.45 \\\\ 0.55 \end{bmatrix} = \mathbf{[0.329,   0.771]}$$

### 7. The Residual Connection ($\mathbf{x}_7 + \mathbf{z}_7$)
We add the attention output directly back to `" dinner"`'s original input vector ($\mathbf{x}_7$):

$$\mathbf{x}_{7,\text{updated}} = [0.90,   0.10] + [0.329,   0.771] = \mathbf{[1.229,   0.871]}$$

While `" dinner"` entered Layer 1 as a static isolated noun ($[0.90,   0.10]$), it exits the first half of Layer 1 as a context-aware entity ($[1.229,   0.871]$), having successfully absorbed the action context of `" prepare"` and the destination context of `" home"`.

## The Residual Connection: Updating Without Overwriting 🛡️

At the conclusion of the Multi-Head Attention block in Layer 1, the model performs an element-wise addition:

$$\mathbf{x}_{\text{mid}} = \mathbf{x}_{\text{in}} + \mathbf{z}_{\text{attn}}$$

Where:
* $\mathbf{x}_{\text{in}} \in \mathbb{R}^{4096}$ is the original token embedding entering Layer 1.
* $\mathbf{z}_{\text{attn}} = \text{Concat}(\text{head}_1, \dots, \text{head}_{32}) W_O \in \mathbb{R}^{4096}$ is the contextual update.

---

### Why Not Just Use the Attention Output Directly? 🛑

If the network only passed $\mathbf{z}_{\text{attn}}$ forward, the token vector would consist entirely of a blended average of *other words' Value vectors*. The model would risk losing the core identity of the current token itself!

The residual connection treats attention not as an overwriter, but as an **additive modification**:

1. **Preserving Identity:** The original dictionary meaning of the token from Layer 0 remains intact as the foundation.
2. **Injecting Context:** The attention block acts as a research assistant, gathering situational clues (e.g., clarifying whether *"apple"* refers to the fruit or the corporation) and adding them as a contextual delta ($\Delta \mathbf{x}$).
3. **The Unbroken Gradient Highway:** Mathematically, the shortcut provides an unobstructed gradient path during training, ensuring earlier token embeddings can receive direct error signals without attenuation.

---

## Part 13: An Architectural Critique — Mixing Distance with Meaning 🧠

Looking deeply at how Transformers handle position reveals a fundamental quirk of modern AI: **Transformers have no separate RAM or variable memory.**

In a traditional computer program, if you define a variable (`user_name = "Alice"`) or track a character in a novel, that fact is stored in a dedicated memory slot. It has nothing to do with "word distance."

Because an LLM pushes everything through a single uniform stream of vectors:
1. **Some attention heads use high-frequency gears** to enforce local grammar (ignoring distant words, acting like a strict sliding window).
2. **Other attention heads use ultra-slow gears** to reach 10,000 words back and retrieve an assigned variable or character trait without a distance penalty.

While this uniform design lets LLMs learn effortlessly from raw text, blending meaning and position into the exact same vector space is why LLMs can occasionally suffer from **entity smearing** (confusing two characters' traits in a long book) or fail to overwrite an old variable when its state changes later in the conversation.

---
