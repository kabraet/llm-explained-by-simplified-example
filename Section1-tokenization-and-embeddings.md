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
