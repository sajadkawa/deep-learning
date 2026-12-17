# 27 — Transformers and Attention Mechanism

---

## Part 1: Why Transformers? From Seq2Seq Bottleneck to Attention

In **Note 26**, the RNN encoder–decoder solved variable-length sequence-to-sequence mapping by compressing the entire input sentence into a single fixed-length context vector $c = h_T$. That single vector creates an **information bottleneck**: for long sentences, early words are overwritten before encoding finishes, and the decoder cannot look back at specific source tokens when translating each target word.

Even with LSTM or GRU gates (**Note 25**), recurrent models suffer from a second fundamental limitation: **sequential computation**. Hidden state $h_t$ depends on $h_{t-1}$, so tokens must be processed one step at a time. On a sequence of length $T$, neither training nor long-range gradient flow can bypass those $T$ sequential steps.

The **Transformer** (Vaswani et al., 2017) removes recurrence entirely and builds sequence modelling purely around **attention**:

1. **Direct access to all positions (no bottleneck):** Instead of reading a single summary vector $c$, every position queries all positions directly and retrieves a relevance-weighted blend of their representations.
2. **Full training parallelism:** Because no step waits for a previous hidden state, all $T$ tokens in a sequence can be processed simultaneously in matrix multiplications.

> Attention was first introduced to let an RNN decoder peek at every encoder hidden state rather than only the last one. The Transformer takes the next logical step: if attention alone can connect any two positions directly, recurrence is no longer needed at all.

---

## Part 2: A High-Level Look at the Transformer

To understand how these pieces fit into a full sequence-to-sequence model, start from the outside and zoom inward. Treated as a black box on a translation task, the Transformer takes a sentence in a source language and outputs its translation in a target language.

Opening the box reveals two components connected together: an **encoder stack** on the left and a **decoder stack** on the right. In the original paper, each stack contains $N = 6$ identical layers (with distinct learned weights per layer).

The diagram below shows all three levels of magnification: the black-box input/output view, the $6$-layer encoder and decoder stacks passing keys and values across, and the internal structure of a single encoder layer.

![Transformer high-level structure — black box, encoder/decoder stacks, single encoder layer](images/transformer_overview.png)

Inside each stack, every layer shares the same blueprint:

- **Each encoder layer has two sub-layers:**
  1. **Self-attention** — lets every input token look at all other input tokens to build a context-aware representation.
  2. **Position-wise feed-forward network (FFN)** — a two-layer MLP applied independently to each token's vector.
- **Each decoder layer has three sub-layers:**
  1. **Masked self-attention** — lets each generated token attend only to earlier output tokens, never future ones.
  2. **Cross-attention** — lets the decoder query the encoder's output representations so it can read the source sentence.
  3. **Position-wise feed-forward network** — identical in structure to the encoder's FFN.

The encoder processes all source tokens in parallel in a single pass. The decoder generates target tokens one at a time at inference (autoregressively), though during training all target positions can be processed in parallel using causal masking.

---

## Part 3: Embeddings and Token Paths

Neural networks operate on vectors, not raw strings. Before entering the encoder stack, each token in the input sequence is mapped to a dense vector via a learned **embedding matrix**. In the original Transformer, every token vector has dimension:

$$d_{\text{model}} = 512$$

This embedding lookup happens **only once**, at the bottom of the encoder (and decoder) stack. Every subsequent encoder layer receives a list of $512$-dimensional vectors — one per token — emitted by the layer directly below it, and outputs a refined list of $512$-dimensional vectors of the exact same shape.

This reveals a defining structural property of the Transformer: **each token flows upward along its own dedicated vector path**:

- In the **self-attention sub-layer**, these paths interact — every token can gather information from every other token in the sequence.
- In the **feed-forward sub-layer**, the paths have zero cross-token dependencies — the exact same FFN weights are applied to each token's vector independently and in parallel.

---

## Part 4: Self-Attention — Intuition and the Q, K, V Framework

Before writing down matrix equations, consider why a token's representation must depend on surrounding tokens. Look at the sentence:

> *"The animal didn't cross the street because it was too tired."*

What does **"it"** refer to — *the animal* or *the street*? To a human, *it* clearly refers to *the animal* because streets do not get tired. A static word embedding for *"it"* is identical in every sentence; the model needs a mechanism that inspects the context and routes meaning from *"animal"* into the vector for *"it"*.

**Self-attention** does exactly this. When encoding *"it"*, the model compares *"it"* against every token in the same sentence, assigns a relevance weight to each token, and builds a new vector for *"it"* as a weighted blend of information from the most relevant tokens.

### The Query–Key–Value Retrieval Analogy

How does the model decide *what* to compare and *what* to blend? Rather than comparing raw embeddings directly, self-attention projects each token into three distinct roles inspired by a soft information-retrieval system:

| Vector | Role in retrieval | Question it answers |
|---|---|---|
| **Query ($q$)** | The search request issued by the current token | *"What context am I looking for?"* |
| **Key ($k$)** | The index label advertised by each token | *"What kind of information do I represent?"* |
| **Value ($v$)** | The actual payload stored at each token | *"If selected, what content should I contribute?"* |

Separating **matching** ($q$ and $k$) from **content** ($v$) gives the model flexibility: a token can advertise one set of syntactic/semantic cues via its key while passing forward a different representation via its value.

Each token embedding $x_i \in \mathbb{R}^{1 \times d_{\text{model}}}$ is projected into these three vectors using three learned weight matrices $W^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, and $W^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$:

$$q_i = x_i W^Q, \qquad k_i = x_i W^K, \qquad v_i = x_i W^V$$

The diagram below illustrates how the same shared projection matrices $W^Q, W^K, W^V$ transform every token embedding into its $q_i, k_i, v_i$ vectors.

![Each token embedding is multiplied by shared W^Q, W^K, W^V matrices to produce query, key, and value vectors](images/qkv_projection.png)

In the original Transformer, $d_k = d_v = 64$ — deliberately smaller than $d_{\text{model}} = 512$ so that running $8$ attention heads in parallel keeps the total dimension $8 \times 64 = 512$ and the total compute comparable to a single full-width layer.

> In **self-attention**, $Q, K,$ and $V$ all come from the same sequence. In **cross-attention** (inside the decoder), $Q$ comes from the decoder while $K$ and $V$ come from the encoder output — the exact same retrieval formula applies, just with queries and keys coming from different sequences.

---

## Part 5: Scaled Dot-Product Attention — Step by Step and Matrix Form

With $q, k, v$ vectors defined for every token, the computation for a single query position proceeds in six concrete steps.

### Six-Step Computation for One Token

Consider a two-token sequence **"Thinking Machines"** and trace how self-attention computes the contextualised output vector $z_1$ for **"Thinking"**:

**Step 1 — Project each token to Q, K, V vectors:**

$$q_1, k_1, v_1 = x_1 W^Q,\ x_1 W^K,\ x_1 W^V \qquad \text{("Thinking")}$$

$$q_2, k_2, v_2 = x_2 W^Q,\ x_2 W^K,\ x_2 W^V \qquad \text{("Machines")}$$

**Step 2 — Score compatibility via dot products:**

For query $q_1$, compute how strongly it matches every key $k_j$:

$$s_1 = q_1 \cdot k_1, \qquad s_2 = q_1 \cdot k_2$$

Higher dot products indicate greater alignment between what token $1$ is searching for and what token $j$ offers.

**Step 3 — Scale the scores by $\sqrt{d_k}$:**

$$s_1' = \frac{s_1}{\sqrt{d_k}}, \qquad s_2' = \frac{s_2}{\sqrt{d_k}}$$

Why divide by $\sqrt{d_k}$? Suppose the components of $q$ and $k$ are independent random variables with mean $0$ and variance $1$. Their dot product $q \cdot k = \sum_{m=1}^{d_k} q_m k_m$ is a sum of $d_k$ unit-variance terms, so it has mean $0$ and **variance $d_k$** (standard deviation $\sqrt{d_k}$). When $d_k$ is large (e.g., $64$), raw dot products grow large in magnitude, pushing the softmax into flat, saturated regions where gradients vanish (**Note 04**). Dividing by $\sqrt{d_k}$ restores unit variance regardless of $d_k$.

**Step 4 — Normalise with softmax:**

$$\alpha_1 = \frac{e^{s_1'}}{\sum_j e^{s_j'}}, \qquad \alpha_2 = \frac{e^{s_2'}}{\sum_j e^{s_j'}}$$

The attention weights $\alpha_j$ are strictly positive and sum to $1$, forming a probability distribution over all tokens in the sequence.

**Step 5 — Weight each value vector:**

$$\alpha_1 v_1, \qquad \alpha_2 v_2$$

Relevant tokens keep most of their value vector; irrelevant tokens with $\alpha_j \approx 0$ are suppressed.

**Step 6 — Sum the weighted values:**

$$z_1 = \alpha_1 v_1 + \alpha_2 v_2$$

The output $z_1$ is no longer the isolated embedding of *"Thinking"* — it is a context-aware blend carrying information from the entire sequence.

### Worked Example

Let $d_k = d_v = 3$ with the following projected vectors for **"Thinking"** (position $1$) and **"Machines"** (position $2$):

$$q_1 = [1, 0, 2], \quad k_1 = [0, 1, 1], \quad v_1 = [1, 2, 3]$$

$$q_2 = [2, 3, 1], \quad k_2 = [1, 1, 0], \quad v_2 = [0, 1, 0]$$

Compute the self-attention output $z_1$ for **"Thinking"**:

1. **Raw scores (Step 2):**
   $$s_1 = q_1 \cdot k_1 = (1)(0) + (0)(1) + (2)(1) = 2$$
   $$s_2 = q_1 \cdot k_2 = (1)(1) + (0)(1) + (2)(0) = 1$$

2. **Scaled scores (Step 3, $\sqrt{d_k} = \sqrt{3} \approx 1.7321$):**
   $$s_1' = \frac{2}{\sqrt{3}} \approx 1.155, \qquad s_2' = \frac{1}{\sqrt{3}} \approx 0.577$$

3. **Softmax weights (Step 4):**
   $$e^{1.155} \approx 3.173, \qquad e^{0.577} \approx 1.781, \qquad \text{sum} = 3.173 + 1.781 = 4.954$$
   $$\alpha_1 = \frac{3.173}{4.954} \approx 0.640, \qquad \alpha_2 = \frac{1.781}{4.954} \approx 0.360$$

4. **Weighted values and sum (Steps 5 & 6):**
   $$z_1 = 0.640\,[1, 2, 3] + 0.360\,[0, 1, 0] = [0.640, 1.280, 1.920] + [0.000, 0.360, 0.000] = [0.640, 1.640, 1.920]$$
   *(Without intermediate rounding, exact weights give $[0.640, 1.640, 1.921]$.)*

For **"Machines"** ($q_2 = [2, 3, 1]$), the exact same steps give $q_2 \cdot k_1 = 4$ and $q_2 \cdot k_2 = 5$, scaled to $2.309$ and $2.887$, yielding softmax weights $[0.360, 0.640]$ and output $z_2 = [0.360, 1.360, 1.080]$ (or $[0.360, 1.360, 1.079]$ without intermediate rounding).

The diagram below traces all six steps for **"Thinking"** on these exact numbers.

![Self-attention — 6 steps for "Thinking" attending to "Thinking" and "Machines"](images/attention_steps.png)

### Matrix Calculation of Self-Attention

In practice, we do not loop word by word. Stack all $n$ token vectors as rows into a single matrix $X \in \mathbb{R}^{n \times d_{\text{model}}}$, and compute all queries, keys, and values in three matrix products:

$$Q = X W^Q \in \mathbb{R}^{n \times d_k}, \qquad K = X W^K \in \mathbb{R}^{n \times d_k}, \qquad V = X W^V \in \mathbb{R}^{n \times d_v}$$

All $n$ attention outputs are then computed simultaneously in one compact formula:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

Tracking the shapes makes every operation clear:
- $Q K^T$ has shape $(n \times d_k)(d_k \times n) = n \times n$. Entry $(i, j)$ is the raw compatibility score between query $i$ and key $j$.
- Dividing by $\sqrt{d_k}$ and applying **row-wise softmax** turns each row $i$ into a probability distribution over all $n$ keys.
- Multiplying the $n \times n$ weight matrix by $V \in \mathbb{R}^{n \times d_v}$ produces $Z \in \mathbb{R}^{n \times d_v}$ — one contextualised output vector per token.

The diagram below shows both stages of the matrix computation and all tensor dimensions.

![Self-attention matrix form — X multiplied by W^Q, W^K, W^V, then softmax(QK^T/sqrt(dk))V](images/attention_matrix.png)

### Attention Dropout and Complexity

Two practical details follow directly from the $n \times n$ attention matrix:

- **Attention dropout:** During training, dropout (typically $p = 0.1$) is applied directly to the softmax attention weights $\text{softmax}(QK^T / \sqrt{d_k})$ before multiplying by $V$. This prevents the network from over-relying on a single token-to-token shortcut.
- **Computational complexity:** Computing $QK^T$ and multiplying the $n \times n$ weights by $V$ costs $O(n^2 \cdot d_k)$ time and $O(n^2)$ memory to store the attention matrix. That quadratic scaling in sequence length $n$ is the price paid for $O(1)$ direct token-to-token paths.

---

## Part 6: Multi-Head Attention

A single attention matrix computes only one weighted average per token. Even if a word needs to track two things at once — for example, *"it"* needing to link to *"animal"* (coreference) while also relating to *"tired"* (predication) — a single softmax distribution blurs those distinct roles into one average.

**Multi-head attention** solves this by running $H$ independent self-attention heads in parallel, each with its own learned projection matrices $(W_h^Q, W_h^K, W_h^V)$:

$$\text{head}_h = \text{Attention}\!\left(X W_h^Q,\ X W_h^K,\ X W_h^V\right), \qquad h = 1, \ldots, H$$

This improves the layer in two ways:
1. **Multiple focus positions simultaneously:** One head can attend strongly to the noun antecedent while another attends to the verb or adjective, without averaging them out.
2. **Multiple representation subspaces:** Each head projects the $d_{\text{model}}$-dimensional embeddings into its own lower-dimensional subspace of size $d_k = d_v = d_{\text{model}} / H$, letting different heads specialise in syntactic, semantic, or local positional patterns.

Because each head produces an output matrix $Z_h \in \mathbb{R}^{n \times d_v}$, their outputs are concatenated along the feature dimension and linearly projected back to $d_{\text{model}}$ through a learned matrix $W^O \in \mathbb{R}^{(H d_v) \times d_{\text{model}}}$:

$$\text{MultiHead}(X) = \text{Concat}(Z_1, Z_2, \ldots, Z_H)\, W^O$$

In the original Transformer, $d_{\text{model}} = 512$, $H = 8$, and $d_k = d_v = 512 / 8 = 64$. Because each head is $8\times$ smaller, the total cost of $8$ heads is roughly the same as a single $512$-dimensional head.

The diagram below illustrates how $H$ parallel heads compute separate attention outputs $Z_h$, concatenate them, and project back to $d_{\text{model}}$ via $W^O$.

![Multi-head attention — H parallel heads each with own projections, outputs concatenated and projected](images/multihead_attention.png)

> Multi-head attention replaces one broad attention average with $H$ specialised subspaces. Different heads routinely learn distinct linguistic roles — one tracking subject–verb agreement, another tracking pronoun coreference, another tracking adjacent tokens.

---

## Part 7: Positional Encoding

Notice a gap in everything built so far: self-attention is **permutation-equivariant**. If you shuffle the rows of $X$ ("dog bites man" vs "man bites dog"), the exact same pairwise dot products and attention weights are computed — just in a shuffled order. Unlike an RNN, which injects order automatically by stepping from $t = 1$ to $T$, attention treats its input as an unordered set.

To give the Transformer access to token order, a **positional encoding** vector $\text{PE}(t) \in \mathbb{R}^{d_{\text{model}}}$ is **added** to each token embedding once, right before the first layer:

$$\text{input}_t = e_t + \text{PE}(t)$$

Why addition rather than concatenation? Adding $\text{PE}(t)$ keeps the vector dimension fixed at $d_{\text{model}}$ without increasing parameter counts, and nudges each embedding into a position-tagged region of $\mathbb{R}^{d_{\text{model}}}$ before $W^Q, W^K, W^V$ project it.

### Sinusoidal Positional Encodings

The original Transformer defines $\text{PE}(t)$ deterministically using alternating sine and cosine waves across the embedding dimensions $2i$ and $2i+1$:

$$\text{PE}(t, 2i) = \sin\!\left(\frac{t}{10000^{2i/d_{\text{model}}}}\right), \qquad \text{PE}(t, 2i+1) = \cos\!\left(\frac{t}{10000^{2i/d_{\text{model}}}}\right)$$

where $t \in \{0, 1, 2, \ldots\}$ is the token's position and $i \in \{0, 1, \ldots, d_{\text{model}}/2 - 1\}$ indexes the frequency pair:

- **Low indices ($i \approx 0$)** oscillate rapidly (wavelength $2\pi$), distinguishing immediately adjacent tokens.
- **High indices ($i \approx d_{\text{model}}/2 - 1$)** oscillate very slowly (wavelength $10000 \cdot 2\pi$), encoding coarse global position.
- **Relative positions as linear transforms:** Because $\sin(t + \Delta t)$ and $\cos(t + \Delta t)$ are linear combinations of $\sin(t)$ and $\cos(t)$, $\text{PE}(t + \Delta t)$ can be expressed as a fixed linear transformation of $\text{PE}(t)$, making relative offsets easy for attention to learn.
- **Extrapolation:** Since the formula is defined for any $t$, it produces valid encodings even for sequences longer than those seen during training (unlike a learned positional embedding table of fixed maximum length).

The diagram below shows positional encodings being added to token embeddings on the left, and the resulting sinusoidal pattern across $20$ positions and $64$ dimensions on the right.

![Positional encoding — embeddings plus PE vectors, and the sinusoidal pattern heatmap](images/positional_encoding.png)

> Positional encoding is added once at the bottom of the encoder and decoder stacks — never re-injected at intermediate layers — because residual connections carry that positional signal upward through the network.

---

## Part 8: Putting Together an Encoder Block

With multi-head self-attention and positional encoding in place, two further ingredients are needed to stack $N = 6$ layers cleanly without vanishing gradients or exploding activations: **residual connections with layer normalisation**, and the **position-wise feed-forward network**.

### Residual Connections and Layer Normalisation

Every sub-layer (both Multi-Head Attention and FFN) is wrapped in a residual skip connection (**Note 21**) followed by **layer normalisation**:

$$\text{output} = \text{LayerNorm}\big(x + \text{Dropout}(\text{sublayer}(x))\big)$$

Why **LayerNorm** instead of BatchNorm (**Note 11**)? Sequence lengths vary across examples, and mini-batches in NLP can have padded tokens or small batch sizes. BatchNorm normalises across the batch dimension, whereas LayerNorm normalises **across the $d_{\text{model}}$ features of each individual token independently**:

$$\text{LayerNorm}(v) = \gamma \odot \frac{v - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \qquad \mu = \frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}} v_j, \quad \sigma^2 = \frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}} (v_j - \mu)^2$$

where $\gamma, \beta \in \mathbb{R}^{d_{\text{model}}}$ are learnable scale and shift parameters. The residual connection $x + \text{sublayer}(x)$ provides a direct gradient highway across deep stacks and lets each layer learn incremental refinements.

The diagram below shows a single residual + LayerNorm wrapper on the left, and both wrappers inside an encoder layer on the right.

![Residual connection and layer normalisation — bypass around sub-layer, full encoder layer](images/residual_layernorm.png)

### Position-Wise Feed-Forward Network (FFN)

Self-attention computes linear combinations of value vectors; without a non-linear transformation afterward, stacking attention layers would lack non-linear feature mixing. Each encoder (and decoder) layer therefore ends with a two-layer MLP applied **independently to each token position**:

$$\text{FFN}(x) = \max(0,\ x W_1 + b_1)\, W_2 + b_2$$

In the original Transformer, $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ expands each token vector from $d_{\text{model}} = 512$ up to $d_{\text{ff}} = 2048$, applies ReLU, and $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$ projects it back down to $512$.

### Complete Encoder Block

Combining Multi-Head Self-Attention, the Position-Wise FFN, and two Add & Norm wrappers gives one complete encoder layer, repeated $N$ times.

The diagram below shows the full encoder block from positional-encoded inputs to contextualised outputs.

![Transformer encoder block — Multi-Head Self-Attention, Add & Norm, FFN, Add & Norm repeated N times](images/transformer_encoder_block.png)

---

## Part 9: The Decoder, Masking, and Output Generation

The encoder maps the entire source sequence into contextualised representations $X_{\text{enc}} \in \mathbb{R}^{n_{\text{src}} \times d_{\text{model}}}$. The decoder's job is to generate the target sequence one token at a time, conditioned on both what it has generated so far and the encoded source sentence.

Each decoder layer adds a **cross-attention** sub-layer between its self-attention and FFN, giving three sub-layers in total (each wrapped with Dropout + Add & Norm):

### Sub-Layer 1 — Causal (Masked) Self-Attention

During training, the full target sentence is already known, so for efficiency we feed the shifted target sequence into the decoder all at once rather than looping step by step. However, when predicting token $t + 1$ from position $t$, the decoder must **not** peek at future target tokens $t + 1, t + 2, \ldots$ — otherwise it would simply copy the answer.

Causal masking enforces this by adding an upper-triangular mask $M$ to the scaled scores **before** softmax:

$$\text{MaskedAttention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V, \qquad M_{ij} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$

Because $e^{-\infty} = 0$, every future position receives exact weight $0$ after softmax, while all allowed past-and-present weights still sum to $1$.

#### Worked Example — Causal Masking

Suppose a $3$-token decoder sequence produces scaled score matrix $S = QK^T / \sqrt{d_k}$:

$$S = \begin{bmatrix} 2.0 & 1.0 & 3.0 \\ 1.0 & 2.0 & 0.5 \\ 0.5 & 1.5 & 2.5 \end{bmatrix} \quad\xrightarrow{+M}\quad S + M = \begin{bmatrix} 2.0 & -\infty & -\infty \\ 1.0 & 2.0 & -\infty \\ 0.5 & 1.5 & 2.5 \end{bmatrix}$$

Applying row-wise softmax ($e^{-\infty} = 0$):
- **Row 1** (position $1$ sees only $1$): $[1.000,\ 0,\ 0]$
- **Row 2** (position $2$ sees $1, 2$): $e^{1.0} = 2.718,\ e^{2.0} = 7.389 \Rightarrow [0.269,\ 0.731,\ 0]$
- **Row 3** (position $3$ sees $1, 2, 3$): $e^{0.5} = 1.649,\ e^{1.5} = 4.482,\ e^{2.5} = 12.182 \Rightarrow [0.090,\ 0.245,\ 0.665]$

Every row is lower-triangular and sums to $1$, allowing parallel training across all $3$ positions with zero information leakage from future tokens.

### Sub-Layer 2 — Cross-Attention (Encoder–Decoder Attention)

Next, the decoder reads the source sequence. Using the output $Z_1$ from masked self-attention as queries, and the **top encoder layer's output** $X_{\text{enc}}$ as both keys and values:

$$Q = Z_1 W^Q, \qquad K = X_{\text{enc}} W^K, \qquad V = X_{\text{enc}} W^V$$

$$Z_2 = \text{LayerNorm}\big(Z_1 + \text{Dropout}(\text{MultiHead}(Q, K, V))\big)$$

Every decoder layer queries the same encoder output $X_{\text{enc}}$, aligning each target word being generated with the relevant source words.

### Sub-Layer 3 — FFN, Final Linear Projection, and Softmax

After the position-wise FFN (identical to the encoder's), the top decoder layer's output vectors pass through a final **Linear layer** mapping $d_{\text{model}} \to |V|$ (vocabulary size, producing logits), followed by **Softmax** to convert logits into next-token probabilities.

The diagram below puts the encoder and decoder layers side by side, showing how cross-attention bridges the two stacks and leads to the final Linear + Softmax output.

![Transformer architecture — encoder and decoder layers with cross-attention connection](images/transformer_architecture.png)

### Training vs Inference

- **Training (parallel):** The entire target sentence (shifted right with a start token `<sos>`) is fed into the decoder at once. Causal masking prevents peeking ahead, and **cross-entropy loss** (**Note 05**) is computed in parallel across all positions against the ground-truth next tokens (typically trained with Adam and a learning-rate warmup schedule, **Note 12**).
- **Inference (autoregressive):** No ground-truth target exists yet. Starting from `<sos>`, the decoder predicts one token (via greedy $\arg\max$ or beam search), appends it to the decoder input, and repeats until `<eos>` — the same autoregressive generation loop introduced in **Note 26**.

---

## Part 10: Why Transformers Replaced RNNs and Architectural Variants

Two structural advantages explain why Transformers replaced recurrent networks across sequence modelling:

1. **Parallelism during training:** An RNN requires $O(T)$ sequential steps before reaching token $T$. A Transformer processes all $T$ positions simultaneously in a small fixed stack of matrix multiplications, saturating modern GPU/TPU tensor cores.
2. **Constant $O(1)$ gradient path length:** In an RNN, gradients connecting token $T$ back to token $1$ traverse $T$ sequential hidden-state Jacobians, causing vanishing gradients (**Note 24**). In self-attention, token $1$ and token $T$ interact in a single matrix product — a path length of $O(1)$ regardless of distance.

The tradeoff is memory and compute for very long sequences: because self-attention forms an $n \times n$ score matrix, its cost scales quadratically as $O(T^2)$ in sequence length $T$ (with $O(T^2 d)$ arithmetic), whereas an RNN uses $O(T)$ memory.

| Property | RNN / LSTM | Transformer |
|---|---|---|
| Training across sequence length $T$ | Sequential — $O(T)$ steps | Parallel — $O(1)$ steps per layer |
| Path length between any two tokens | $O(T)$ | $O(1)$ |
| Long-range dependency capture | Degrades over long spans | Direct pairwise attention |
| Complexity / memory in length $T$ | $O(T)$ | $O(T^2)$ |

### Architectural Variants

Depending on the task, modern models often keep only one half of the original encoder–decoder Transformer (explored in detail in **Note 33**):

| Variant | Components used | Attention mask | Representative models & tasks |
|---|---|---|---|
| **Encoder-only** | Encoder stack | Bidirectional (unmasked) | **BERT** — classification, NER, embeddings |
| **Decoder-only** | Decoder stack (no cross-attn) | Causal (lower-triangular) | **GPT** family, LLMs — autoregressive text generation |
| **Encoder–Decoder** | Full encoder + decoder | Bidirectional enc + causal dec + cross-attn | **Vaswani Transformer, T5, BART** — translation, summarisation |

> The Transformer trades sequential time for parallel matrix compute and $O(T)$ memory for $O(T^2)$ memory. For sequences of hundreds to thousands of tokens, that tradeoff unlocked massive scaling across NLP and beyond.

---

## Summary

- Transformers eliminate the seq2seq fixed-context bottleneck (**Note 26**) and RNN sequential bottleneck by letting every token attend directly to every other token in parallel
- At a high level, the original Transformer stacks $N = 6$ encoder layers (self-attention + FFN) and $N = 6$ decoder layers (masked self-attention + cross-attention + FFN)
- Tokens are embedded into $d_{\text{model}} = 512$ vectors once at the bottom; each token follows its own path upward, interacting across paths only inside attention layers
- Self-attention projects each token into Query (what it seeks), Key (what it offers), and Value (its content) via learned matrices $W^Q, W^K, W^V$, and computes $\text{Attention}(Q, K, V) = \text{softmax}(QK^T / \sqrt{d_k})V$
- Dividing scores by $\sqrt{d_k}$ keeps dot-product variance near $1$ as $d_k$ grows, preventing softmax saturation and vanishing gradients
- Multi-head attention runs $H = 8$ parallel attention heads in $d_k = 64$ subspaces, concatenates their outputs, and projects via $W^O$ so the layer can capture multiple relationships at once
- Sinusoidal positional encoding adds position fingerprints $e_t + \text{PE}(t)$ once at the input because attention itself is permutation-equivariant
- Each sub-layer uses a residual connection and layer normalisation — $\text{LayerNorm}(x + \text{Dropout}(\text{sublayer}(x)))$ — followed by a position-wise two-layer FFN ($512 \to 2048 \to 512$)
- The decoder uses causal masking ($-\infty$ above the diagonal before softmax) to block future tokens during parallel training, cross-attention ($Q$ from decoder, $K, V$ from encoder) to read the source, and a final Linear + Softmax layer to predict token probabilities
- Transformers replaced RNNs due to parallel training and $O(1)$ gradient path length between distant tokens, at the cost of $O(T^2)$ attention complexity in sequence length $T$
