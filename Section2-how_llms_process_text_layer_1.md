# How LLMs Process Text: A First-Principles Guide to Layer 1 (The First Attention Block & Rotary Position Embeddings)

Following the passive input lookup at **Layer 0** (where raw text is tokenized and mapped to static, unpositioned vectors), the model steps into the dynamic processing engine of the Transformer: **Layer 1**.

At Layer 0, the word vectors possess rich, dictionary-like semantics but **zero concept of sentence order**. Without Layer 1, the model cannot distinguish between *"I'm going home to prepare for dinner."* and *"Dinner prepare to going home for I'm."* 

This guide explores the first half of Layer 1: how the model splits static word vectors into specialized seekers (**Queries**), directories (**Keys**), and payloads (**Values**), and how **Rotary Position Embeddings (RoPE)** geometrically binds word order into their relationship.

---

## Part 1: The Three Personas of a Word (Query, Key, and Value) 🎯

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

---

## Part 2: Linear Projection — A Numerical 3D Toy Example 🧮

To see how an unpositioned Query is created, let's simplify a standard high-dimensional model down to just **3 dimensions** per vector and a **2-dimensional Query**.

Let the pre-normalized input embedding for **`"prepare"`** be:
$$\mathbf{x}_{\text{prepare}} = [0.8, \; 0.1, \; 0.9]$$

Where the coordinates represent:
* **$x_1 = 0.8$** (*"How much is this a verb?"* $\rightarrow$ High)
* **$x_2 = 0.1$** (*"How much is this a location?"* $\rightarrow$ Low)
* **$x_3 = 0.9$** (*"How much does this require a target noun/goal?"* $\rightarrow$ High)

Our trained Query matrix ($W_Q$) has stabilized into two specialized question columns:
$$W_Q = \begin{bmatrix} 0.1 & 0.7 \\ 0.9 & 0.1 \\ 0.2 & 0.8 \end{bmatrix}$$

Multiplying the input vector by the matrix columns ($\mathbf{q} = \mathbf{x} \cdot W_Q$):
* **$q_1$ (Column 1):** $(0.8 \times 0.1) + (0.1 \times 0.9) + (0.9 \times 0.2) = \mathbf{0.35}$ (Weak signal; `"prepare"` is not looking for a location)
* **$q_2$ (Column 2):** $(0.8 \times 0.7) + (0.1 \times 0.1) + (0.9 \times 0.8) = \mathbf{1.29}$ (Strong signal! `"prepare"` is actively looking for its target event/noun)

The resulting unrotated Query vector is:
$$\mathbf{q}_{\text{prepare}} = [0.35, \; 1.29]$$

---

## Part 3: Rotary Position Embeddings (RoPE) — Why We Rotate 🔄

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
* **Query & Key handle matchmaking:** They must know positional offsets to calculate relative distance.
* **Value ($\mathbf{v}$) is never rotated:** The Value vector carries the raw semantic facts (e.g., the concept of *"dinner"* or *"home"*). If we rotated the Value vector, we would distort the word's fundamental meaning as it travels to subsequent layers.

---

## Part 4: Step-by-Step Layer 1 Walkthrough (Numerical Example) 🔢

Let's trace **`" dinner"`** (position $m = 7$) as it gathers context in our example sentence:
`"I'm going home to prepare for dinner."`

For this hand-verifiable walkthrough, we'll use a **2D head dimension** ($d_{\text{head}} = 2$) and a rotation speed of **$\theta = 0.5 \text{ radians}$** per token step.

### 1. Input Embeddings ($\mathbf{x}_n$)
The four tokens we will watch are represented by these static Layer 0 inputs:
* **`" home"` ($n=3$):** $\mathbf{x}_3 = [0.20, \; 0.90]$
* **`" prepare"` ($n=5$):** $\mathbf{x}_5 = [0.80, \; 0.40]$
* **`" dinner"` ($n=7$):** $\mathbf{x}_7 = [0.90, \; 0.10]$
* **`"."` ($n=8$):** $\mathbf{x}_8 = [0.10, \; 0.10]$

### 2. Projecting Q, K, and V
Using our learned weight matrices, we project the tokens to get the Query for the active token (`" dinner"`) and the Keys/Values for all context tokens:
* **Query ($\mathbf{q}_7$):** $\mathbf{x}_7 \cdot W_Q = \mathbf{[0.90, \; 0.10]}$
* **Key (`" home"`):** $\mathbf{k}_3 = \mathbf{[0.34, \; 0.76]}$
* **Key (`" prepare"`):** $\mathbf{k}_5 = \mathbf{[0.72, \; 0.48]}$
* **Key (`" dinner"`):** $\mathbf{k}_7 = \mathbf{[0.74, \; 0.26]}$
* **Value (`" home"`):** $\mathbf{v}_3 = \mathbf{[0.10, \; 1.00]}$
* **Value (`" prepare"`):** $\mathbf{v}_5 = \mathbf{[0.40, \; 0.80]}$
* **Value (`" dinner"`):** $\mathbf{v}_7 = \mathbf{[0.45, \; 0.55]}$

### 3. Applying RoPE Rotation
We rotate the Queries and Keys by their position angles ($\alpha = p \times 0.5 \text{ rad}$):

* **Active Query ($\mathbf{q}_{7,\text{rot}}$) at Step 7 ($\alpha = 3.5 \text{ rad}$):**
  $$x_{\text{rot}} = 0.90 \cos(3.5) - 0.10 \sin(3.5) = -0.808$$
  $$y_{\text{rot}} = 0.90 \sin(3.5) + 0.10 \cos(3.5) = -0.409$$
  $$\mathbf{q}_{7,\text{rot}} = \mathbf{[-0.808, \; -0.409]}$$

* **Key ($\mathbf{k}_{3,\text{rot}}$) at Step 3 ($\alpha = 1.5 \text{ rad}$):** $\mathbf{k}_{3,\text{rot}} = \mathbf{[-0.734, \; +0.393]}$
* **Key ($\mathbf{k}_{5,\text{rot}}$) at Step 5 ($\alpha = 2.5 \text{ rad}$):** $\mathbf{k}_{5,\text{rot}} = \mathbf{[-0.864, \; +0.046]}$
* **Key ($\mathbf{k}_{7,\text{rot}}$) at Step 7 ($\alpha = 3.5 \text{ rad}$):** $\mathbf{k}_{7,\text{rot}} = \mathbf{[-0.602, \; -0.503]}$

*(Note: Value vectors $\mathbf{v}_3$, $\mathbf{v}_5$, and $\mathbf{v}_7$ bypass RoPE entirely, retaining their pristine semantic coordinates.)*

### 4. Attention Dot Products & Causal Masking
We calculate the raw compatibility scores ($S = \mathbf{q}_{7,\text{rot}} \cdot \mathbf{k}_{n,\text{rot}}$), divide by the head scale factor ($\sqrt{d_k} = \sqrt{2} \approx 1.414$), and mask any future positions ($n > 7$):

* **`" home"` ($n=3$):** $(-0.808 \times -0.734) + (-0.409 \times 0.393) = 0.432 \quad \xrightarrow{\div 1.414} \quad \mathbf{+0.306}$ (Allowed)
* **`" prepare"` ($n=5$):** $(-0.808 \times -0.864) + (-0.409 \times 0.046) = 0.679 \quad \xrightarrow{\div 1.414} \quad \mathbf{+0.480}$ (Allowed)
* **`" dinner"` ($n=7$):** $(-0.808 \times -0.602) + (-0.409 \times -0.503) = 0.692 \quad \xrightarrow{\div 1.414} \quad \mathbf{+0.489}$ (Allowed)
* **`"."` ($n=8$):** Future token is causally masked out $\rightarrow$ $\mathbf{-\infty}$

### 5. Softmax Probability Conversion
We pass our scaled scores through the softmax equation ($\sum e^{s_j} = 4.605$):
* **`" home"` Softmax Weight:** $e^{0.306} / 4.605 = \mathbf{0.295 \quad (29.5\%)}$
* **`" prepare"` Softmax Weight:** $e^{0.480} / 4.605 = \mathbf{0.351 \quad (35.1\%)}$
* **`" dinner"` Softmax Weight:** $e^{0.489} / 4.605 = \mathbf{0.354 \quad (35.4\%)}$

### 6. Blending the Unrotated Values ($\mathbf{v}_n$)
We multiply each token's attention percentage by its unrotated Value vector and sum them up to produce the attention output ($\mathbf{z}_7$):
$$\mathbf{z}_7 = 0.295 \begin{bmatrix} 0.10 \\ 1.00 \end{bmatrix} + 0.351 \begin{bmatrix} 0.40 \\ 0.80 \end{bmatrix} + 0.354 \begin{bmatrix} 0.45 \\ 0.55 \end{bmatrix} = \mathbf{[0.329, \; 0.771]}$$

### 7. The Residual Connection ($\mathbf{x}_7 + \mathbf{z}_7$)
We add the attention output directly back to `" dinner"`'s original input vector ($\mathbf{x}_7$):
$$\mathbf{x}_{7,\text{updated}} = [0.90, \; 0.10] + [0.329, \; 0.771] = \mathbf{[1.229, \; 0.871]}$$

While `" dinner"` entered Layer 1 as a static isolated noun ($[0.90, \; 0.10]$), it exits the first half of Layer 1 as a context-aware entity ($[1.229, \; 0.871]$), having successfully absorbed the action context of `" prepare"` and the destination context of `" home"`.

---

## Part 5: The KV-Cache — Where Keys and Values Live Forever 💾

In real-world serving infrastructure (like vLLM or Hugging Face TGI), language models generate text **autoregressively** (one word at a time). 

To predict the next word at step $N$, the model must inspect the context of all past words. Recalculating $\mathbf{q}$, $\mathbf{k}$, and $\mathbf{v}$ vectors for every single past word on every step would waste massive GPU memory bandwidth.

To solve this, models use the **KV-Cache**:
1. **Keys ($\mathbf{k}$) and Values ($\mathbf{v}$) are computed once** when a word is first processed, and stored permanently in GPU High Bandwidth Memory (VRAM).
2. **Queries ($\mathbf{q}$) are discarded immediately** after their step is processed. A Query is only used to ask what *current* context is needed; it will never be queried by future words.

Because **RoPE applies position rotation directly to Keys once**, the rotated Keys ($\mathbf{k}_{\text{rot}}$) can be safely cached in VRAM and looked up later. As new words appear, the model never has to shift, recalculate, or alter past entries in the cache!
