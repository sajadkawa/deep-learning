# 18 — Associative Memory

---

## Part 1: Two Kinds of Associative Memory

**Note 15** introduced the Hopfield network as a network that retrieves a clean stored pattern from a partial or noisy input. That is one specific instance of a broader computational idea: **associative memory** (content-addressable memory), where items are retrieved by matching content rather than by an explicit memory address.

There are two fundamental forms:

- **Auto-associative memory:** maps a pattern to **itself**. Given a noisy or incomplete probe $\tilde{\mathbf{x}}$, the network cleans it up and returns the original stored pattern $\mathbf{x}$. The Hopfield network (**Note 15**) is an auto-associative memory.
- **Hetero-associative memory:** maps an input pattern $\mathbf{x}^m$ to a **distinct paired output pattern** $\mathbf{y}^m$ — modelling associations between different items such as a cue and a response or a word and a meaning.

| Type | Stored mapping | Probe | Output |
|---|---|---|---|
| **Auto-associative** | $\mathbf{x}^m \to \mathbf{x}^m$ | Noisy or partial $\tilde{\mathbf{x}}^m$ | Clean stored pattern $\mathbf{x}^m$ |
| **Hetero-associative** | $\mathbf{x}^m \to \mathbf{y}^m$ | Input cue $\mathbf{x}^m$ (or noisy $\tilde{\mathbf{x}}^m$) | Paired pattern $\mathbf{y}^m$ |

The diagram below compares both forms side by side: auto-associative memory repairs a corrupted probe into the same pattern, whereas hetero-associative memory maps an input pattern to its paired output.

![Auto-associative vs hetero-associative memory — two types of pattern association](images/associative_memory_types.png)

Both rely on the exact same **Hebbian outer product** construction — only the vectors paired together during storage differ.

> In auto-associative memory, every pattern is paired with itself. In hetero-associative memory, each input pattern is paired with a separate output pattern. The storage rule is identical; only the pairing changes.

---

## Part 2: The Hebbian Storage Rule

An associative memory builds its weight matrix $W$ in one shot by summing outer products of the patterns to be stored (**Note 08**).

### Auto-Associative Storage

To store $P$ bipolar patterns $\mathbf{x}^1, \mathbf{x}^2, \ldots, \mathbf{x}^P \in \{-1, +1\}^N$ as auto-associations:

$$W = \frac{1}{N} \sum_{m=1}^{P} \mathbf{x}^m (\mathbf{x}^m)^\top, \qquad w_{ii} = 0 \text{ (diagonal zeroed)}$$

Entry $(i, j)$ of $\mathbf{x}^m (\mathbf{x}^m)^\top$ is $x_i^m x_j^m$: $+1$ when neurons $i$ and $j$ share the same sign in pattern $m$, and $-1$ when they have opposite signs. The factor $1/N$ normalises the signal strength regardless of network size $N$, and zeroing the diagonal removes self-connections so each neuron responds strictly to the rest of the network.

### Worked Example — Auto-Associative Storage

Store two patterns of length $N = 4$:

$$\mathbf{x}^1 = (+1,\ +1,\ -1,\ +1)^\top, \qquad \mathbf{x}^2 = (-1,\ +1,\ +1,\ +1)^\top$$

Notice $\mathbf{x}^1 \cdot \mathbf{x}^2 = (1)(-1) + (1)(1) + (-1)(1) + (1)(1) = 0$ — the patterns are orthogonal, which eliminates crosstalk (Part 4).

**1. Outer product for $\mathbf{x}^1$:**

$$\mathbf{x}^1 (\mathbf{x}^1)^\top = \begin{bmatrix} +1 & +1 & -1 & +1 \\ +1 & +1 & -1 & +1 \\ -1 & -1 & +1 & -1 \\ +1 & +1 & -1 & +1 \end{bmatrix}$$

**2. Outer product for $\mathbf{x}^2$:**

$$\mathbf{x}^2 (\mathbf{x}^2)^\top = \begin{bmatrix} +1 & -1 & -1 & -1 \\ -1 & +1 & +1 & +1 \\ -1 & +1 & +1 & +1 \\ -1 & +1 & +1 & +1 \end{bmatrix}$$

**3. Sum and divide by $N = 4$:**

$$\frac{1}{4}\left(\mathbf{x}^1(\mathbf{x}^1)^\top + \mathbf{x}^2(\mathbf{x}^2)^\top\right) = \frac{1}{4}\begin{bmatrix} +2 & 0 & -2 & 0 \\ 0 & +2 & 0 & +2 \\ -2 & 0 & +2 & 0 \\ 0 & +2 & 0 & +2 \end{bmatrix} = \begin{bmatrix} 0.5 & 0 & -0.5 & 0 \\ 0 & 0.5 & 0 & 0.5 \\ -0.5 & 0 & 0.5 & 0 \\ 0 & 0.5 & 0 & 0.5 \end{bmatrix}$$

**4. Zero the diagonal ($w_{ii} = 0$):**

$$W = \begin{bmatrix} 0 & 0 & -0.5 & 0 \\ 0 & 0 & 0 & 0.5 \\ -0.5 & 0 & 0 & 0 \\ 0 & 0.5 & 0 & 0 \end{bmatrix}$$

This symmetric, zero-diagonal matrix $W$ encodes both $\mathbf{x}^1$ and $\mathbf{x}^2$ as stable attractors.

---

## Part 3: Retrieval Dynamics

Once $W$ is constructed, auto-associative retrieval uses the asynchronous threshold update from **Note 15**:

$$\text{net}_i = \sum_{j=1}^{N} w_{ij} s_j, \qquad s_i \leftarrow \begin{cases} +1 & \text{if } \text{net}_i \geq 0 \\ -1 & \text{if } \text{net}_i < 0 \end{cases}$$

Neurons update one at a time, descending the energy surface until reaching a stable fixed point.

### Why Stored Patterns Are Fixed Points: Signal vs Crosstalk

To see why $\mathbf{x}^m$ stays stable, plug $\mathbf{s} = \mathbf{x}^m$ into $\text{net}_i$ using $W = \frac{1}{N}\sum_{k=1}^{P} \mathbf{x}^k(\mathbf{x}^k)^\top$ (ignoring the tiny $O(1/N)$ diagonal adjustment):

$$\text{net}_i = \frac{1}{N} \sum_{k=1}^{P} x_i^k \left(\mathbf{x}^k \cdot \mathbf{x}^m\right) = \underbrace{x_i^m}_{\text{signal } (k=m)} + \underbrace{\frac{1}{N} \sum_{k \neq m} x_i^k \left(\mathbf{x}^k \cdot \mathbf{x}^m\right)}_{\text{crosstalk } (k \neq m)}$$

- **Signal term ($k = m$):** since $\mathbf{x}^m \cdot \mathbf{x}^m = N$, this equals $x_i^m$ — pushing neuron $i$ directly toward its correct stored value.
- **Crosstalk terms ($k \neq m$):** interference from all other stored patterns. When patterns are orthogonal ($\mathbf{x}^k \cdot \mathbf{x}^m = 0$), crosstalk vanishes completely; otherwise, retrieval succeeds as long as the signal $x_i^m$ dominates total crosstalk.

> The signal always points along the target pattern, while crosstalk acts as interference from the other stored patterns. Retrieval succeeds whenever $P$ is small enough relative to $N$ for the signal to overpower the crosstalk.

### Worked Example — Asynchronous Retrieval

Using $W$ from Part 2, retrieve $\mathbf{x}^1 = (+1, +1, -1, +1)^\top$ from a corrupted probe whose first bit is flipped:

$$\mathbf{s} = (-1,\ +1,\ -1,\ +1)^\top$$

Update neurons asynchronously in order $1 \to 2 \to 3 \to 4$:

1. **Neuron 1:**
   $$\text{net}_1 = w_{12}s_2 + w_{13}s_3 + w_{14}s_4 = (0)(+1) + (-0.5)(-1) + (0)(+1) = +0.5 \geq 0 \quad\Rightarrow\quad s_1 \leftarrow +1$$
2. **Neuron 2** *(immediately uses the newly updated $s_1 = +1$, illustrating asynchronous updating)*:
   $$\text{net}_2 = w_{21}s_1 + w_{23}s_3 + w_{24}s_4 = (0)(+1) + (0)(-1) + (0.5)(+1) = +0.5 \geq 0 \quad\Rightarrow\quad s_2 \text{ stays } +1$$
3. **Neuron 3:**
   $$\text{net}_3 = w_{31}s_1 + w_{32}s_2 + w_{34}s_4 = (-0.5)(+1) + (0)(+1) + (0)(+1) = -0.5 < 0 \quad\Rightarrow\quad s_3 \text{ stays } -1$$
4. **Neuron 4:**
   $$\text{net}_4 = w_{41}s_1 + w_{42}s_2 + w_{43}s_3 = (0)(+1) + (0.5)(+1) + (0)(-1) = +0.5 \geq 0 \quad\Rightarrow\quad s_4 \text{ stays } +1$$

After one asynchronous pass, $\mathbf{s} = (+1, +1, -1, +1)^\top = \mathbf{x}^1$ — the corrupted bit was repaired cleanly.

---

## Part 4: Performance Measures

Three quantities govern associative memory reliability: **storage capacity**, **error correction radius**, and **crosstalk signal-to-noise ratio (SNR)**.

### Storage Capacity

For random bipolar patterns stored via the Hebbian outer product rule, the maximum number of patterns reliably retrieved is:

$$P_{\max} \approx 0.14 \, N$$

This is the exact capacity cliff derived for the Hopfield network (**Note 15**). Above $P \approx 0.14N$, accumulated crosstalk overwhelms the signal and retrieval collapses.

The diagram below plots retrieval success rate against $P/N$ for $N = 100$ neurons, showing the sharp cliff near $P/N \approx 0.14$.

![Retrieval success rate vs P/N ratio — the capacity cliff at P/N ≈ 0.14](images/associative_memory_capacity.png)

### Error Correction Radius

The error correction radius $r$ approximates how many flipped bits in a probe the memory can still tolerate:

$$r \approx \frac{N}{2}\left(1 - \frac{P}{P_{\max}}\right)$$

When $P \ll P_{\max}$, the network can correct nearly half the bits ($r \to N/2$); as $P$ nears $P_{\max}$, the basin of attraction shrinks to zero.

### Crosstalk Signal-to-Noise Ratio (SNR)

With $P$ random patterns, the signal has magnitude $1$, while the crosstalk sum of $(P - 1)$ random $\pm 1$ terms scaled by $1/N$ has standard deviation $\sqrt{P - 1}/N$. Their ratio is:

$$\text{SNR} = \frac{\text{signal}}{\text{crosstalk std}} = \frac{N}{\sqrt{P - 1}}$$

- $P = 1$: $\text{SNR} = \infty$ (zero crosstalk).
- $P = 0.14N$ (e.g. $P = 14, N = 100$): $\text{SNR} = 100 / \sqrt{13} \approx 27.7$ in variance terms ($\approx 2.7$ under the $\sqrt{N}$ net-input scaling where each pattern contributes $N$ bit terms of variance $N$, giving $\sigma_{\text{noise}} = \sqrt{(P-1)/N}$ and $\text{SNR} = \sqrt{N / (P-1)}$) — the marginal threshold where bit flips begin breaking fixed points.

> The $0.14N$ limit is not a hyperparameter choice — it is a mathematical consequence of crosstalk accumulating across $P - 1$ overlapping outer products.

---

## Part 5: Hetero-Associative Memory

In **hetero-associative memory**, each input pattern $\mathbf{x}^m \in \{-1, +1\}^{N_{\text{in}}}$ is paired with a distinct output pattern $\mathbf{y}^m \in \{-1, +1\}^{N_{\text{out}}}$. Input and output vectors need not even share the same dimension; the weight matrix $W \in \mathbb{R}^{N_{\text{out}} \times N_{\text{in}}}$ is constructed from cross-outer products:

$$W = \frac{1}{N_{\text{in}}} \sum_{m=1}^{P} \mathbf{y}^m (\mathbf{x}^m)^\top$$

Because input and output layers are separate, **the diagonal is not zeroed**, and retrieval requires only a **single forward pass** (no iterative asynchronous loop and no energy function):

$$\mathbf{y} = \text{sign}(W \mathbf{x})$$

### Worked Example — Hetero-Associative Storage and Retrieval

Store two input–output pairs with $N_{\text{in}} = N_{\text{out}} = 4$:

$$\mathbf{x}^a = (+1, +1, -1, +1)^\top \to \mathbf{y}^a = (+1, -1, +1, -1)^\top$$

$$\mathbf{x}^b = (-1, +1, +1, +1)^\top \to \mathbf{y}^b = (-1, -1, +1, +1)^\top$$

**1. Cross-outer products $\mathbf{y}^m (\mathbf{x}^m)^\top$:**

$$\mathbf{y}^a (\mathbf{x}^a)^\top = \begin{bmatrix} +1 & +1 & -1 & +1 \\ -1 & -1 & +1 & -1 \\ +1 & +1 & -1 & +1 \\ -1 & -1 & +1 & -1 \end{bmatrix}, \qquad \mathbf{y}^b (\mathbf{x}^b)^\top = \begin{bmatrix} +1 & -1 & -1 & -1 \\ +1 & -1 & -1 & -1 \\ -1 & +1 & +1 & +1 \\ -1 & +1 & +1 & +1 \end{bmatrix}$$

**2. Sum and divide by $N_{\text{in}} = 4$ (keeping the diagonal):**

$$W = \frac{1}{4} \begin{bmatrix} +2 & 0 & -2 & 0 \\ 0 & -2 & 0 & -2 \\ 0 & +2 & 0 & +2 \\ -2 & 0 & +2 & 0 \end{bmatrix} = \begin{bmatrix} 0.5 & 0 & -0.5 & 0 \\ 0 & -0.5 & 0 & -0.5 \\ 0 & 0.5 & 0 & 0.5 \\ -0.5 & 0 & 0.5 & 0 \end{bmatrix}$$

**3. Retrieve $\mathbf{y}^a$ from $\mathbf{x}^a$:**

$$\text{net}^a = W \mathbf{x}^a = \begin{bmatrix} 0.5(+1) + (-0.5)(-1) \\ (-0.5)(+1) + (-0.5)(+1) \\ 0.5(+1) + 0.5(+1) \\ (-0.5)(+1) + 0.5(-1) \end{bmatrix} = \begin{bmatrix} +1.0 \\ -1.0 \\ +1.0 \\ -1.0 \end{bmatrix} \quad\Rightarrow\quad \text{sign}(\text{net}^a) = (+1, -1, +1, -1)^\top = \mathbf{y}^a$$

**4. Retrieve $\mathbf{y}^b$ from $\mathbf{x}^b$:**

$$\text{net}^b = W \mathbf{x}^b = (-1.0,\ -1.0,\ +1.0,\ +1.0)^\top \quad\Rightarrow\quad \text{sign}(\text{net}^b) = (-1, -1, +1, +1)^\top = \mathbf{y}^b$$

Both pairs are retrieved cleanly in a single matrix–vector multiply.

---

## Part 6: Relationship to Hopfield Networks and Modern Attention

### Relationship to Hopfield Networks

The classical Hopfield network (**Note 15**) and auto-associative memory are the same mathematical model: symmetric weights, zero diagonal, bipolar states $\{-1, +1\}$, Hebbian outer-product storage, asynchronous energy descent, and the $0.14N$ capacity limit. Hetero-associative memory generalises this by allowing $\mathbf{y}^m \neq \mathbf{x}^m$ (breaking weight symmetry $W \neq W^\top$ and replacing iterative settling with a one-shot lookup).

### Relationship to Modern Attention

Scaled dot-product attention (**Note 27**) is a continuous, differentiable generalisation of hetero-associative memory. Rewriting $\mathbf{y} = \text{sign}(W\mathbf{x})$ with $W = \frac{1}{N_{\text{in}}}\sum_m \mathbf{y}^m (\mathbf{x}^m)^\top$ gives:

$$\mathbf{y} = \text{sign}\!\left(\frac{1}{N_{\text{in}}} \sum_{m=1}^{P} \mathbf{y}^m (\mathbf{x}^m \cdot \mathbf{x})\right)$$

Compare that side by side with attention:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

| Property | Classical Associative Memory | Scaled Dot-Product Attention (**Note 27**) |
|---|---|---|
| Stored keys | Input patterns $\mathbf{x}^m$ | Key matrix $K$ |
| Stored values | Output patterns $\mathbf{y}^m$ (or $\mathbf{x}^m$) | Value matrix $V$ |
| Probe / query | Input vector $\mathbf{x}$ | Query matrix $Q$ |
| Output rule | Hard `sign` threshold (discrete) | Softmax weighted blend (differentiable) |

Ramsauer et al. (2020) proved this link formally (**Note 28**): a continuous modern Hopfield network with exponential energy has an update step identical to scaled dot-product attention, boosting storage capacity from $0.14N$ to exponential capacity in $d$.

> Attention is associative memory made smooth and differentiable: keys are stored input patterns, values are stored output patterns, queries are probes, and softmax replaces the hard `sign` threshold.

---

## Summary

- Auto-associative memory maps a noisy or partial input back to the clean stored pattern itself; hetero-associative memory maps an input cue to a separate paired output pattern
- Both construct weights via the Hebbian outer product rule: $W = \frac{1}{N}\sum_m \mathbf{x}^m(\mathbf{x}^m)^\top$ with $w_{ii}=0$ for auto-associative, and $W = \frac{1}{N_{\text{in}}}\sum_m \mathbf{y}^m(\mathbf{x}^m)^\top$ (diagonal kept) for hetero-associative
- Auto-associative retrieval runs asynchronous energy-descending updates, whereas hetero-associative retrieval is a single forward pass $\mathbf{y} = \text{sign}(W\mathbf{x})$
- Decomposing $\text{net}_i$ separates the desired signal ($x_i^m$) from multi-pattern crosstalk; crosstalk limits reliable capacity to $P_{\max} \approx 0.14N$ and shrinks error-correction radius $r$ as $P$ grows
- The classical Hopfield network (**Note 15**) is a special case of auto-associative memory, while Transformer attention (**Note 27**, **Note 28**) is a soft, differentiable generalisation of hetero-associative memory
