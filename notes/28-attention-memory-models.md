# 28 — Attention and Memory Models

---

## Part 1: Soft vs Hard Attention

**Note 27** developed scaled dot-product attention as a weighted sum over all value vectors:

$$\text{out} = \sum_{i} \alpha_i v_i, \qquad \alpha_i \in (0, 1), \quad \sum_i \alpha_i = 1$$

This is **soft attention**: every position contributes smoothly in proportion to its softmax weight $\alpha_i$. Because softmax and weighted summation are smooth, differentiable operations, gradients flow straight through $\alpha_i$ to the query and key projections during standard backpropagation.

**Hard attention** instead makes a discrete choice and selects **only one** position:

$$\text{out} = v_{j^*}, \qquad j^* = \arg\max_i \alpha_i \quad \text{(or } j^* \sim \text{Categorical}(\alpha)\text{)}$$

Hard attention is sharp and interpretable — the model attends strictly to one location and ignores all others — and can save compute when only one patch is read. However, $\arg\max$ (or discrete sampling) is **not differentiable**: infinitesimally changing the attention scores either keeps $j^*$ unchanged (zero gradient) or jumps discontinuously to another index. Training hard attention therefore requires reinforcement learning (e.g. REINFORCE) or Gumbel-softmax relaxations rather than plain backpropagation.

| Property | Soft Attention | Hard Attention |
|---|---|---|
| Output rule | Smooth blend $\sum_i \alpha_i v_i$ | Single item $v_{\arg\max \alpha}$ |
| Differentiable? | Yes — trained end-to-end with backprop | No — requires RL / gradient estimators |
| Focus | Distributed across relevant positions | Crisp selection of one position |
| Typical usage | Transformers, NMT, memory networks | Hard patch/glimpse selection |

### Worked Example — Soft vs Hard Output

Suppose $3$ memory/value vectors $v_1 = [1.0, 0.0]$, $v_2 = [0.5, 0.5]$, $v_3 = [0.0, 1.0]$ receive attention weights $\alpha = [0.406,\ 0.328,\ 0.266]$:

- **Soft attention:**
  $$\text{out}_{\text{soft}} = 0.406[1.0, 0.0] + 0.328[0.5, 0.5] + 0.266[0.0, 1.0] = [0.570,\ 0.430]$$
- **Hard attention ($\arg\max \alpha = 1$):**
  $$\text{out}_{\text{hard}} = v_1 = [1.000,\ 0.000]$$

Soft attention blends all three vectors smoothly; hard attention returns $v_1$ cleanly but discards $v_2$ and $v_3$ and blocks ordinary gradients.

> Soft attention trades crisp single-item selection for end-to-end differentiability. Nearly all modern attention architectures — including Transformers and neural memory networks — rely on soft attention for stable gradient-based training.

---

## Part 2: Attention Variants — Scoring Functions and Source Roles

In **Note 27**, we studied **scaled dot-product self-attention** and **cross-attention** inside the Transformer. Stepping back, attention is a general computational primitive that varies along two axes: **how compatibility scores are computed** and **where queries, keys, and values come from**.

### Scoring Functions: Additive vs Multiplicative

Before the Transformer, seq2seq attention introduced two main ways to score a query $q$ against a key $k_i$:

1. **Additive (Bahdanau) attention:** concatenates or adds projected query and key vectors through a small single-hidden-layer MLP with $\tanh$:
   $$e_i = v_a^T \tanh(W_q q + W_k k_i)$$
   Useful when $q$ and $k_i$ have different dimensions, though slower because each $(q, k_i)$ pair runs through an MLP.
2. **Multiplicative / Scaled Dot-Product (Luong / Vaswani) attention:** computes an inner product directly (with optional weight matrix $W$ or $\sqrt{d_k}$ scaling):
   $$e_i = \frac{q^T k_i}{\sqrt{d_k}}$$
   Replaces the MLP with fast batched matrix multiplication $QK^T$, which is why Transformers use it exclusively.

### Self-Attention vs Cross-Attention

Under the same $\text{Attention}(Q, K, V)$ interface (**Note 27**):

- **Self-attention ($Q, K, V$ from the same sequence $X$):** maps a sequence of context-independent embeddings into context-dependent representations in one parallel step (e.g. distinguishing *"bank"* in *"river bank"* vs. *"bank account"*).
- **Cross-attention ($Q$ from target/controller, $K, V$ from source/memory):** queries an external sequence or memory bank to retrieve relevant context.

> Whether additive or dot-product, self or cross, every soft attention layer performs the same two-step pattern: score query–key compatibility, normalise with softmax, and return a weighted sum of values.

---

## Part 3: Memory-Augmented Networks

Standard neural networks store knowledge in two places: **weights** (slow to change, frozen after training) and **hidden states** (fast to update, but tiny fixed-size vectors of dimension $d$). Neither lets a model store hundreds of distinct facts cleanly at runtime without overwriting older ones.

**Memory-augmented neural networks** separate computation from storage by giving a neural **controller** (an LSTM or MLP) read/write access to an **external memory matrix**:

$$M \in \mathbb{R}^{N \times d}$$

containing $N$ addressable memory slots, each a $d$-dimensional vector. Instead of cramming an entire history into one hidden vector, the controller can store distinct items in separate slots and retrieve or update them selectively via soft attention.

### The Read Operation

Reading from $M$ is identical to scaled dot-product attention (**Note 27**), with memory slots $M_i$ serving as both keys and values. Given controller query $q_t \in \mathbb{R}^d$:

$$\alpha_i = \frac{\exp(q_t \cdot M_i / \sqrt{d})}{\sum_{j=1}^N \exp(q_t \cdot M_j / \sqrt{d})}, \qquad r_t = \sum_{i=1}^{N} \alpha_i M_i$$

### The Write Operation (Erase and Add)

Writing updates every memory slot smoothly in proportion to its attention weight $\alpha_i$, using a **forget/erase vector** $e_t \in [0, 1]^d$ (produced via sigmoid) and an **add vector** $a_t \in \mathbb{R}^d$:

$$M_i \leftarrow M_i \odot (1 - \alpha_i e_t) + \alpha_i a_t$$

Slots with $\alpha_i \approx 1$ have selected components erased and replaced by $a_t$; slots with $\alpha_i \approx 0$ remain virtually untouched.

The diagram below illustrates the controller interacting with the external memory matrix through soft-attention read and write heads.

![Memory-augmented network — controller, external memory, read and write heads](images/memory_augmented_network.png)

### Worked Example — Read and Write Trace

Consider a $3$-slot memory ($N = 3, d = 2$) and controller query $q_t = [0.8,\ 0.2]$:

$$M = \begin{bmatrix} 1.0 & 0.0 \\ 0.5 & 0.5 \\ 0.0 & 1.0 \end{bmatrix}$$

**1. Read scores and weights ($\sqrt{d} = \sqrt{2} \approx 1.4142$):**

$$s_1 = \frac{0.8(1.0) + 0.2(0.0)}{\sqrt{2}} = \frac{0.800}{1.4142} = 0.566$$

$$s_2 = \frac{0.8(0.5) + 0.2(0.5)}{\sqrt{2}} = \frac{0.500}{1.4142} = 0.354$$

$$s_3 = \frac{0.8(0.0) + 0.2(1.0)}{\sqrt{2}} = \frac{0.200}{1.4142} = 0.141$$

Applying softmax gives $\alpha = [0.406,\ 0.328,\ 0.266]$ and read vector:

$$r_t = 0.406[1.0, 0.0] + 0.328[0.5, 0.5] + 0.266[0.0, 1.0] = [0.570,\ 0.430]$$

**2. Write update** with erase vector $e_t = [1.0,\ 1.0]$ and add vector $a_t = [0.0,\ 1.0]$:

- **Slot $M_1$ ($\alpha_1 = 0.406$):**
  $$M_1^{\text{new}} = [1.0, 0.0] \odot (1 - 0.406[1, 1]) + 0.406[0, 1] = [0.594,\ 0.000] + [0.000,\ 0.406] = [0.594,\ 0.406]$$
- **Slot $M_2$ ($\alpha_2 = 0.328$):**
  $$M_2^{\text{new}} = [0.5, 0.5] \odot [0.672,\ 0.672] + [0.000,\ 0.328] = [0.336,\ 0.664]$$
- **Slot $M_3$ ($\alpha_3 = 0.266$):**
  $$M_3^{\text{new}} = [0.0, 1.0] \odot [0.734,\ 0.734] + [0.000,\ 0.266] = [0.000,\ 1.000]$$

Notice how $M_1$ (the highest-attention slot) absorbs the largest update while $M_3$ stays unchanged along its active coordinate.

> External memory decouples storage capacity from hidden-state dimension. Rather than forcing all history into $d$ numbers, the model scales memory linearly with $N$ slots while keeping every read and write differentiable.

---

## Part 4: The Neural Turing Machine

The **Neural Turing Machine** (NTM, Graves et al., 2014) is the foundational memory-augmented architecture. It pairs an LSTM or feedforward controller with an external memory matrix and learns algorithmic tasks (copying, sorting, associative recall) strictly from input–output examples.

What makes the NTM distinct is its **hybrid addressing pipeline**, combining two complementary ways to locate memory slots:

1. **Content-based addressing:** finds slots whose stored vectors match a controller key $k_t$ via cosine similarity and a sharpening strength $\beta_t > 0$:
   $$w_t^c(i) = \frac{\exp\!\big(\beta_t \cdot \cos(k_t, M_i)\big)}{\sum_j \exp\!\big(\beta_t \cdot \cos(k_t, M_j)\big)}, \qquad \cos(k_t, M_i) = \frac{k_t \cdot M_i}{\|k_t\|\,\|M_i\|}$$
2. **Location-based addressing:** allows sequential stepping regardless of content. An interpolation gate $g_t \in (0, 1)$ blends content weights with the previous step's weights $w_{t-1}$, a shift weighting $s_t$ rotates attention left/stay/right across adjacent slots, and $\gamma_t \ge 1$ sharpens the shifted distribution:
   $$w_t^g = g_t w_t^c + (1 - g_t) w_{t-1}, \qquad \tilde{w}_t(i) = \sum_j w_t^g(j)\, s_t(i - j), \qquad w_t(i) = \frac{\tilde{w}_t(i)^{\gamma_t}}{\sum_j \tilde{w}_t(j)^{\gamma_t}}$$

Combining content lookup (random access) with location shifting (sequential traversal like a Turing tape head) enables the NTM to iterate cleanly through variable-length blocks stored in memory. Because every gate and shift is continuous, the entire NTM trains end-to-end with backpropagation through time (**Note 24**).

The diagram below traces how the controller emits addressing parameters through content lookup, interpolation, shifting, and memory read/write.

![Neural Turing Machine addressing pipeline — content lookup, interpolation, shift, and memory read/write](images/ntm_addressing.png)

---

## Part 5: Attention as Associative Memory

**Note 15** introduced the Hopfield network as an auto-associative memory storing patterns as energy minima, and **Note 18** extended it to hetero-associative retrieval. Attention shares the exact same mathematical structure:

- **Keys $K$** correspond to stored memory patterns
- **Query $q$** corresponds to the noisy or partial retrieval cue
- **Values $V$** correspond to the associated output patterns
- **Softmax weights $\alpha = \text{softmax}(q K^T / \sqrt{d_k})$** measure content similarity
- **Output $\alpha V$** returns a smooth, differentiable retrieval

Classical Hopfield networks (**Note 15**) use binary updates and saturate near $0.14N$ patterns. Ramsauer et al. (2020) proved that **modern continuous Hopfield networks** with an exponential energy function have a single-step update rule that is **mathematically equivalent to scaled dot-product attention**:

$$\text{Hopfield update} = \text{softmax}\!\left(\beta\, q K^T\right) K, \qquad \text{Attention} = \text{softmax}\!\left(\frac{q K^T}{\sqrt{d_k}}\right) V$$

Replacing $\beta$ with $1/\sqrt{d_k}$ and allowing separate values $V \ne K$ turns Hopfield energy minimisation into an attention layer — explaining both why attention acts as high-capacity associative memory (storing exponentially many patterns in $d$) and why stacking Transformer layers iteratively refines memory lookups.

> Attention is differentiable associative memory. Keys are stored addresses, queries are retrieval cues, and each attention layer performs one smooth, parallel content-addressable lookup.

---

## Summary

- Soft attention computes a smooth weighted blend $\sum_i \alpha_i v_i$ trainable with backpropagation; hard attention selects a single index via $\arg\max$ and requires reinforcement learning or discrete estimators
- Attention mechanisms vary by scoring function (additive MLP vs fast dot-product) and by whether $Q, K, V$ come from the same sequence (self-attention) or an external source (cross-attention)
- Memory-augmented networks give a neural controller an external matrix $M \in \mathbb{R}^{N \times d}$, decoupling storage capacity from hidden-state size via differentiable read and erase-add write operations
- The Neural Turing Machine combines content-based addressing (cosine similarity) with location-based addressing (interpolation, circular shift, sharpening) to support both random access and sequential memory traversal
- Scaled dot-product attention is mathematically equivalent to one update step of a modern continuous Hopfield network, acting as a high-capacity, differentiable associative memory (**Note 15**, **Note 18**)
