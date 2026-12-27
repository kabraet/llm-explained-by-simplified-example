# How LLMs Process Text — Layer 1 (Part 2): Normalization & The SwiGLU Feed-Forward Network 🧠

Once a token finishes the first half of Layer 1, it has completed cross-token communication. To clarify transformer terminology: 'Self' denotes that the sequence attends to itself (unlike cross-attention in translation models, which attends to an external input), while 'Multi-Head' means the embedding dimension is projected into multiple parallel subspaces. Rather than sequential steps, they combine into a single unified operation: Multi-Head Self-Attention (MHSA).

Every Transformer layer consists of two distinct operational blocks with opposite responsibilities:

| Layer 1 Block | Looks at Other Tokens? | Mechanism | Primary Job | Analogy |
|:---|:---|:---|:---|:---|
| **Block 1: Multi-Head Self-Attention** | **Yes** (Context-dependent) | Cross-token routing via rotated $Q \cdot K^T$ and unrotated $V$ blending | Mixes surrounding words together so `" dinner"` knows it is tied to `" prepare"` and `" home"`. | 🗣️ **Networking / Communication** |
| **Block 2: Feed-Forward Network (FFN)** | **No** (Operates on each Post-Attention Residual Connection vector independently) | Dense matrix projections ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) applied to each token alone | Retrieves internal factual associations and semantic concepts stored in the model's weights. | 📖 **Individual Memory Lookup** |

```
Input Tokens: ["I'm", "going", "home", "to", "prepare", "for", "dinner"]
                                │
                                ▼
┌───────────────────────────────────────────────────────────────┐
│ BLOCK 1: Multi-Head Self-Attention                            │
│ (Tokens interact with each other via Q, K, V + RoPE)          │
└───────────────────────────────────────────────────────────────┘
                                │
                         [Residual +]
                                │
                                ▼
┌───────────────────────────────────────────────────────────────┐
│ BLOCK 2: Pre-FFN RMSNorm + SwiGLU Feed-Forward Network        │
│ (Each token is processed in strict 100% isolation)            │
└───────────────────────────────────────────────────────────────┘
                                │
                         [Residual +]
                                │
                                ▼
                     Handoff to Layer 2
```

---

## Part 14: The Gateway to the FFN — Root Mean Square Normalization (RMSNorm) 🧼

When the attention output $\mathbf{z}_7 = [0.329, 0.771]$ was added to the original static embedding: $\mathbf{x}_7 = [0.90, 0.10]$ via the first residual connection, our `" dinner"` token vector grew to:

$$\mathbf{x}_{\text{mid}} = [1.229, 0.871]$$

If growing vectors were passed directly into the matrix multiplications of the FFN across 32+ layers, the coordinate values would balloon uncontrollably. Modern LLMs apply **Root Mean Square Normalization (RMSNorm)** as a numerical thermostat to calibrate the vector's magnitude back to a healthy baseline without altering the geometric direction it points in:

$$\mathbf{x}_{\text{norm}} = \frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \boldsymbol{\gamma}$$

---

### Understanding the Dimensions ($x_i$) and the Two Divisions 🔍

In our simplified 2D toy model, a vector has $d = 2$ coordinates ($[x_1, \; x_2]$). In production models like Llama 3 8B ($d = 4,096$) or 70B ($d = 8,192$), the exact same formula averages across all $4,096$ or $8,192$ coordinates.

RMSNorm performs **two separate divisions** at different points in the calculation, which explains why the numerical stabilizer $\epsilon = 10^{-6}$ (`1e-6`) is required inside the square root:

| Division Stage | Operation | Denominator | Can It Be Zero? | Role of $\epsilon = 10^{-6}$ |
|:---|:---|:---|:---|:---|
| **Division 1 (Inside the Root)** | Mean of squared coordinates | **$d$** (number of dimensions, e.g., $2$ or $4,096$) | **No** (fixed positive integer) | Not needed here; dividing by $d$ is always safe. |
| **Division 2 (Outside the Root)** | Magnitude scaling of the vector | **$\text{RMS}$** (overall vector length) | **Yes** (if a vector is $[0.0, \; 0.0]$ or underflows in 16-bit precision) | **Critical safety net:** Guarantees the denominator is at least $\sqrt{10^{-6}} = 0.001$, preventing `NaN` GPU crashes during Division 2. |

---

### The Two Scaling Phases of RMSNorm ⚖️

| Phase | Mathematical Operation | Purpose | Parameter Type |
|:---|:---|:---|:---|
| **Phase A: Magnitude Normalization** | $\bar{\mathbf{x}} = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})}$ | Scales the vector so its root-mean-square coordinate length equals exactly $1.0$. | Non-parametric (purely deterministic math). |
| **Phase B: Learnable Channel Scaling ($\boldsymbol{\gamma}$)** | $\mathbf{x}_{\text{norm}} = \bar{\mathbf{x}} \odot \boldsymbol{\gamma}$ | Multiplies each coordinate by a learned weight to emphasize or quiet specific dimensions. | Trainable weight vector (initialized to $[1.0, \; 1.0]$). |

---

### Worked Example A: Applying RMSNorm to Attention Output $\mathbf{z}_7$ 🧮

To see how RMSNorm calibrates an arbitrary vector, let's apply it directly to the raw attention output $\mathbf{z}_7 = [0.329, \; 0.771]$:

| Step | Operation | Formula | Calculation & Result |
|:---|:---|:---|:---|
| **1. Square Coordinates** | Square each element $x_i$ | $x_i^2$ | $x_1^2 = 0.329^2 = 0.108241$<br>$x_2^2 = 0.771^2 = 0.594441$ |
| **2. Mean of Squares** | Divide sum of squares by $d=2$ | $\frac{1}{d}\sum_{i=1}^d x_i^2$ | $\frac{0.108241 + 0.594441}{2} = \mathbf{0.351341}$ |
| **3. Compute RMS** | Square root of mean plus $\epsilon = 10^{-6}$ | $\sqrt{\text{Mean} + \epsilon}$ | $\sqrt{0.351341 + 0.000001} \approx \mathbf{0.59274}$ |
| **4. Normalize Coordinates** | Divide each coordinate by RMS| $\bar{\mathbf{z}}_7 = \frac{\mathbf{z}_7}{\text{RMS}}$ | $\bar{z}_{7,1} = \frac{0.329}{0.59274} \approx \mathbf{0.5551}$ |
| | | | $\bar{z}_{7,2} = \frac{0.771}{0.59274} \approx \mathbf{1.3007}$ |
| **5. Apply Gain ($\boldsymbol{\gamma}$)** | Multiply by learned scale $\boldsymbol{\gamma}$ | $\bar{\mathbf{z}}_7 \odot \boldsymbol{\gamma}$ | With default $\boldsymbol{\gamma} = [1.0, \; 1.0]$:<br>$\mathbf{z}_{\text{norm}} = \mathbf{[0.5551, \; 1.3007]}$ |
| | | | *(If training learned [0.8, 1.5] output becomes [0.4441, 1.9511])* |
| **6. Verification** | Re-calculate RMS of normalized vector | $\sqrt{\frac{0.5551^2 + 1.3007^2}{2}}$ | $\sqrt{\frac{0.3081 + 1.6919}{2}} = \sqrt{1.0000} = \mathbf{1.0000}$ |

---

### Worked Example B: Applying Pre-FFN RMSNorm to $\mathbf{x}_{\text{mid}}$ 🧮

In the actual Layer 1 pipeline, RMSNorm is applied to the post-attention residual vector $\mathbf{x}_{\text{mid}} = [1.229, \; 0.871]$ right before it enters the FFN:

| Step | Calculation | Result |
|:---|:---|:---|
| **1. Mean of Squares** | $\frac{1.229^2 + 0.871^2}{2} = \frac{1.5104 + 0.7586}{2}$ | $\mathbf{1.1345}$ |
| **2. Root Mean Square ($\text{RMS}$)** | $\sqrt{1.1345 + 10^{-6}}$ | $\mathbf{1.0651}$ |
| **3. Normalized Vector ($\mathbf{x}_{\text{norm}}$)** | $\frac{[1.229, \; 0.871]}{1.0651} \odot [1.0, \; 1.0]$ | $\mathbf{[1.154, \; 0.818]}$ |

---

## Part 15: Inside the SwiGLU Feed-Forward Network ⚙️

During the FFN stage, **`" dinner"` never looks at `" home"` or `" prepare"` again**. Instead, the normalized vector $\mathbf{x}_{\text{norm}}$ passes through a **SwiGLU (Swish-Gated Linear Unit)** block.

SwiGLU splits the incoming vector into two parallel branches (**Propose** and **Filter**) before compressing the result back down:

```
                       ┌──► [Up Projection: W_up] ─────────► [u: Candidate Values] ──┐
                       │                                                            │
[Normalized Token x] ──┤                                                            ▼
                       │                                               [Filter: Multiply ⊙] ──► [Compress: W_down] ──► Output
                       │                                                            ▲
                       └──► [Gate Projection: W_gate] ──► [SiLU] ──► [g_act: Filter Masks] ┘
```

$$\text{SwiGLU}(\mathbf{x}_{\text{norm}}) = \Big( \text{SiLU}(\mathbf{x}_{\text{norm}} W_{\text{gate}}) \odot (\mathbf{x}_{\text{norm}} W_{\text{up}}) \Big) W_{\text{down}}$$

---

### Step 1: The Up Projection ($W_{\text{up}}$) — Proposing Parametric Knowledge 📚

The Up Projection expands the vector from the compact residual stream dimension ($d_{\text{model}} = 4,096$ in Llama 3 8B, or $2$ in our toy model) into a much wider hidden workspace ($d_{\text{ffn}} = 14,336$, an expansion ratio of $\approx 3.5\times$, or $3$ in our toy model):

$$\mathbf{u} = \mathbf{x}_{\text{norm}} \cdot W_{\text{up}}$$

| Architectural Question | How Modern LLMs Work |
|:---|:---|
| **Where does new knowledge come from?** | The columns of $W_{\text{up}}$ act as learned concept detectors (parametric memory). While the static initial embedding provides only an isolated, context-blind representation of a word, projecting the context-enriched residual stream through $W_{\text{up}}$ into the higher-dimensional workspace provides the geometric capacity to trigger and unpack specific factual associations. |
| **Why is $W_{\text{up}}$ much more powerful after Attention?** | A single word in isolation is ambiguous (`"bank"` could mean river or finance). Because Attention already loaded `"prepare"` and `"home"` onto the `"dinner"` vector, the combined coordinates act as a **precision retrieval key**, firing neurons specifically tied to *home-cooked evening meals*. |
| **Why doesn't $W_{\text{up}}$ filter out irrelevant knowledge on its own?** | Matrix multiplication is **strictly linear** (weighted addition). Because embedding coordinates participate in multiple concepts simultaneously, any strong signal for `"dinner"` inevitably bleeds into partially related columns like *"restaurant checks"* or *"formal banquets"* (crosstalk). Linear math cannot execute an `IF A AND NOT B` condition on its own. |

---

### Step 2: The Gate Projection ($W_{\text{gate}}$) & $\text{SiLU}$ — Conditional Filtering 🚪

To eliminate the linear crosstalk generated by $W_{\text{up}}$, the parallel Gate branch projects the same input vector through $W_{\text{gate}}$ and applies the smooth, non-linear **$\text{SiLU}$ (Sigmoid Linear Unit)** activation function:

$$\mathbf{g} = \mathbf{x}_{\text{norm}} \cdot W_{\text{gate}}, \qquad \text{SiLU}(g_j) = \frac{g_j}{1 + e^{-g_j}}$$

The activated gate vector $\mathbf{g}_{\text{act}}$ and candidate vector $\mathbf{u}$ are then combined via **element-wise multiplication ($\odot$)**:

$$\mathbf{h} = \mathbf{g}_{\text{act}} \odot \mathbf{u}$$

| Scenario | Candidate Signal from $W_{\text{up}}$ ($u_j$) | Non-Linear Gate from $\text{SiLU}(g_j)$ | Filtered Output ($h_j = g_{\text{act}, j} \times u_j$) |
|:---|:---|:---|:---|
| **Home Cooking Concept** | $+3.50$ (Strong match) | $+3.80 \rightarrow \text{SiLU} \approx \mathbf{+0.98}$ | $3.50 \times 0.98 = \mathbf{+3.43}$ (**Passed through**) |
| **Formal Banquet Crosstalk** | $+2.10$ (Unwanted bleed from `"dinner"`) | $-4.20 \rightarrow \text{SiLU} \approx \mathbf{-0.06}$ | $2.10 \times (-0.06) \approx \mathbf{-0.12}$ (**Silenced**) |
| **Unrelated Concept** | $+0.40$ (Weak noise) | $0.00 \rightarrow \text{SiLU} = \mathbf{0.00}$ | $0.40 \times 0.00 = \mathbf{0.00}$ (**Zeroed out**) |

---

### Step 3: The Down Projection ($W_{\text{down}}$) — Compressing $14,336 \rightarrow 4,096$ 🗜️

Once the gate has silenced irrelevant dimensions, $\mathbf{h}$ is still a wide vector ($14,336$ dimensions in an 8B model, or $3$ in our toy model). The Down Projection matrix $W_{\text{down}}$ compresses it back to $d_{\text{model}}$ via matrix multiplication:

$$\mathbf{z}_{\text{ffn}} = \mathbf{h} \cdot W_{\text{down}}$$

```
Wide Filtered Vector h [1 x 14,336]:
[ h_1,   h_2,   h_3,   ...,   h_14336 ]
   │      │      │               │
   ▼      ▼      ▼               ▼
 ┌───────────────────────────────────────┐
 │   W_1,k  W_2,k  W_3,k  ...  W_14336,k │  <-- Column "k" of W_down (14,336 weights)
 └───────────────────────────────────────┘
   │
   └──────► Sum all products together ─────► Produces single output coordinate: z_k
```

| Compression Principle | Why Surviving Knowledge Is Not Lost |
|:---|:---|
| **Weighted Linear Blending** | Each of the $4,096$ columns in $W_{\text{down}}$ computes a dot product across all $14,336$ elements of $\mathbf{h}$ ($z_k = \sum_{j=1}^{14,336} h_j W_{j,k}$), blending active features into the target dimension. |
| **High Sparsity** | Because the $\text{SiLU}$ gate zeroed out most irrelevant dimensions in Step 2, only a small handful of active features in $\mathbf{h}$ carry non-zero values. |
| **Linear Superposition** | A $4,096$-dimensional space can hold thousands of nearly orthogonal directions simultaneously without collision, allowing $W_{\text{down}}$ to pack the active findings cleanly onto the residual highway. |

---

## Part 16: Weight Lifecycle, Matrix Counts & Hardware Footprint 💻

Understanding how the FFN matrices live in memory clarifies how modern LLMs scale and run on hardware:

| Architectural Aspect | How Modern LLMs Operate |
|:---|:---|
| **Training vs. Inference** | **During Training:** $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$ are variable 2D weight matrices updated continuously via backpropagation.<br>**At Inference:** All weight matrices are **100% frozen (read-only)**. Only the token vectors ($\mathbf{x}, \mathbf{u}, \mathbf{g}, \mathbf{h}$) change dynamically with the prompt. |
| **Why 1 Shared $W_{\text{up}}$ per Layer (Not 1 per Token)?** | **Parameters & Sharing:** Creating a separate W_(up) for each of the 128,256 vocabulary tokens would require ≈ 7.5 Trillion parameters per layer, wasting VRAM and preventing synonyms like "dinner" and "supper" from sharing knowledge. <br> **Context-Conditional Retrieval:** A static token in isolation has "less to say" and is highly ambiguous (e.g., "apple" as fruit vs. company). Factual retrieval must be driven by the token combined with its textual context. |
| **Total Matrices Across a Model** | **Dense Models (Llama 3 8B):** 1 FFN per layer $\rightarrow$ **$32$** $W_{\text{up}}$ matrices total.<br>**Mixture-of-Experts (Mixtral 8x7B):** 8 expert FFNs per layer $\rightarrow$ $32 \times 8 =$ **$256$** $W_{\text{up}}$ matrices total. |

---

### Complete RAM / VRAM Breakdown (Llama 3 8B Example) 📦

While 32 layers of $W_{\text{up}}$ alone take only $\approx 3.76\text{ GB}$ in 16-bit precision (`bfloat16`), a complete layer contains **7 weight matrices**:

| Component Block | Matrix | Dimensions | Parameters (per Layer) | Size in 16-bit (`bfloat16`) |
|:---|:---|:---|:---|:---|
| **SwiGLU FFN** | **$W_{\text{up}}$** | $4,096 \times 14,336$ | $58.7\text{M}$ | $117.4\text{ MB}$ |
| **SwiGLU FFN** | **$W_{\text{gate}}$** | $4,096 \times 14,336$ | $58.7\text{M}$ | $117.4\text{ MB}$ |
| **SwiGLU FFN** | **$W_{\text{down}}$** | $14,336 \times 4,096$ | $58.7\text{M}$ | $117.4\text{ MB}$ |
| **Attention** | **$W_Q$** | $4,096 \times 4,096$ <br> (32 heads with $4096 \times 128$) | $16.8\text{M}$ | $33.6\text{ MB}$ |
| **Attention** | **$W_K$** (GQA) <br> Grouped-Query Attention | $4,096 \times 1,024$ <br> (8 heads with $4096 \times 128$) | $4.2\text{M}$ | $8.4\text{ MB}$ |
| **Attention** | **$W_V$** (GQA) <br> Grouped-Query Attention | $4,096 \times 1,024$ <br> (8 heads with $4096 \times 128$) | $4.2\text{M}$ | $8.4\text{ MB}$ |
| **Attention** | **$W_O$** | $4,096 \times 4,096$ | $16.8\text{M}$ | $33.6\text{ MB}$ |
| **Layer Subtotal** | **7 Matrices** | — | **$218.1\text{M}$ params** | **$436.2\text{ MB}$ per layer** |
| **All 32 Layers + Vocab Heads** | **Full 8B Model** | $32 \times 436.2\text{ MB} + 2.1\text{ GB Vocab}$ | **$\approx 8.03\text{ Billion}$** | **$\approx 16.06\text{ GB}$** ($\approx 5.5\text{ GB}$ in 4-bit) |

---

## Part 17: Step-by-Step Toy Numerical Walkthrough of SwiGLU 🧮

Continuing with our normalized `" dinner"` vector $\mathbf{x}_{\text{norm}} = [1.154, \; 0.818]$ from Part 14, we expand from $d_{\text{model}} = 2$ to $d_{\text{ffn}} = 3$ and compress back to $d_{\text{model}} = 2$ using fixed toy matrices:

$$W_{\text{up}} = \begin{bmatrix} 0.2 & 0.6 & 0.3 \\ -0.5 & 0.1 & 0.7 \end{bmatrix}, \quad W_{\text{gate}} = \begin{bmatrix} 0.5 & -0.2 & 0.1 \\ 0.1 & 0.8 & -0.4 \end{bmatrix}, \quad W_{\text{down}} = \begin{bmatrix} 0.4 & -0.1 \\ 0.8 & 0.5 \\ -0.3 & 0.2 \end{bmatrix}$$

| Stage | Mathematical Operation | Coordinate Calculation | Resulting Vector |
|:---|:---|:---|:---|
| **1. Up Projection ($\mathbf{u}$)** | $\mathbf{x}_{\text{norm}} \cdot W_{\text{up}}$ | $u_1 = (1.154 \times 0.2) + (0.818 \times -0.5) = -0.178$<br>$u_2 = (1.154 \times 0.6) + (0.818 \times 0.1) = 0.774$<br>$u_3 = (1.154 \times 0.3) + (0.818 \times 0.7) = 0.919$ | $\mathbf{u} = \mathbf{[-0.178, \; 0.774, \; 0.919]}$ |
| **2. Gate Projection ($\mathbf{g}$)** | $\mathbf{x}_{\text{norm}} \cdot W_{\text{gate}}$ | $g_1 = (1.154 \times 0.5) + (0.818 \times 0.1) = 0.659$<br>$g_2 = (1.154 \times -0.2) + (0.818 \times 0.8) = 0.423$<br>$g_3 = (1.154 \times 0.1) + (0.818 \times -0.4) = -0.212$ | $\mathbf{g} = \mathbf{[0.659, \; 0.423, \; -0.212]}$ |
| **3. Non-Linear Activation ($\mathbf{g}_{\text{act}}$)** | $\text{SiLU}(g_j) = \frac{g_j}{1 + e^{-g_j}}$ | $\text{SiLU}(0.659) = \frac{0.659}{1 + e^{-0.659}} = 0.434$<br>$\text{SiLU}(0.423) = \frac{0.423}{1 + e^{-0.423}} = 0.256$<br>$\text{SiLU}(-0.212) = \frac{-0.212}{1 + e^{0.212}} = -0.095$ | $\mathbf{g}_{\text{act}} = \mathbf{[0.434, \; 0.256, \; -0.095]}$ |
| **4. Element-Wise Gating ($\mathbf{h}$)** | $\mathbf{g}_{\text{act}} \odot \mathbf{u}$ | $h_1 = 0.434 \times (-0.178) = -0.077$<br>$h_2 = 0.256 \times 0.774 = 0.198$<br>$h_3 = -0.095 \times 0.919 = -0.087$ | $\mathbf{h} = \mathbf{[-0.077, \; 0.198, \; -0.087]}$ |
| **5. Down Projection ($\mathbf{z}_{\text{ffn}}$)** | $\mathbf{h} \cdot W_{\text{down}}$ | $z_{\text{ffn},1} = (-0.077 \times 0.4) + (0.198 \times 0.8) + (-0.087 \times -0.3) = 0.154$<br>$z_{\text{ffn},2} = (-0.077 \times -0.1) + (0.198 \times 0.5) + (-0.087 \times 0.2) = 0.089$ | $\mathbf{z}_{\text{ffn}} = \mathbf{[0.154, \; 0.089]}$ |

---

## Part 18: The Final Residual Connection & Complete Layer 1 Summary 🗺️

To finish Layer 1, the model adds the compressed FFN knowledge update $\mathbf{z}_{\text{ffn}}$ directly back onto the pre-FFN residual vector $\mathbf{x}_{\text{mid}}$ (**not** onto the normalized vector $\mathbf{x}_{\text{norm}}$):

$$\mathbf{x}_{\text{out}} = \mathbf{x}_{\text{mid}} + \mathbf{z}_{\text{ffn}} = [1.229, \; 0.871] + [0.154, \; 0.089] = \mathbf{[1.383, \; 0.960]}$$

Here is the complete coordinate journey of the **`" dinner"`** token across all of Layer 1:

| Pipeline Stage | Vector Value | Dimensionality | Semantic State of the `" dinner"` Token |
|:---|:---|:---|:---|
| **1. Layer 0 Input ($\mathbf{x}_7$)** | $[0.900, \; 0.100]$ | $d_{\text{model}} = 2$ | Static dictionary noun with zero awareness of surrounding words or sentence position. |
| **2. Rotated Query ($\mathbf{q}_{7,\text{rot}}$)** | $[-0.808, \; -0.409]$ | $d_{\text{head}} = 2$ | Rotated by $3.5\text{ rad}$ via RoPE (Position 7) to search for verbs and locations. |
| **3. Attention Output ($\mathbf{z}_7$)** | $[0.329, \; 0.771]$ | $d_{\text{model}} = 2$ | Context update blended from unrotated Values of `" prepare"` and `" home"`. |
| **4. Post-Attention Residual ($\mathbf{x}_{\text{mid}}$)** | $[1.229, \; 0.871]$ | $d_{\text{model}} = 2$ | Original token identity preserved and enriched with situational sentence context. |
| **5. Pre-FFN RMSNorm ($\mathbf{x}_{\text{norm}}$)** | $[1.154, \; 0.818]$ | $d_{\text{model}} = 2$ | Magnitude stabilized to $\text{RMS} = 1.0$ to prevent numerical explosion in the FFN. |
| **6. Expanded & Filtered FFN ($\mathbf{h}$)** | $[-0.077, \; 0.198, \; -0.087]$ | $d_{\text{ffn}} = 3$ | Parametric world knowledge proposed by $W_{\text{up}}$ and filtered by $\text{SiLU}(W_{\text{gate}})$. |
| **7. Compressed FFN Output ($\mathbf{z}_{\text{ffn}}$)** | $[0.154, \; 0.089]$ | $d_{\text{model}} = 2$ | Surviving factual associations compressed back to the residual stream dimension via $W_{\text{down}}$. |
| **8. Layer 1 Final Output ($\mathbf{x}_{\text{out}}$)** | **$[1.383, \; 0.960]$** | $d_{\text{model}} = 2$ | Fully contextualized and knowledge-enriched vector ready to enter **Layer 2**. |
