# 16 — Boltzmann Machine and Restricted Boltzmann Machine

---

## Part 1: Stochastic Neurons, Architecture, and Temperature

**Note 08** introduced the Boltzmann machine as an energy-based generative model, and **Note 15** studied Hopfield networks as deterministic associative memories. Unlike standard feedforward networks — which map an input $x$ to a single deterministic output $\hat{y}$ — a **Boltzmann machine** aims to learn the **probability distribution** of the training data so it can represent uncertainty and generate plausible patterns.

### Binary Stochastic Neurons

Every neuron in a standard Boltzmann machine takes a binary state: $1$ (active / ON) or $0$ (inactive / OFF). Rather than thresholding a weighted sum deterministically, each neuron uses a **probability** to decide whether to turn ON:

- A deterministic neuron with activation $0.8$ outputs $0.8$ (or always fires if thresholded above $0.5$).
- A stochastic neuron with firing probability $0.8$ turns ON ($1$) with $80\%$ probability and OFF ($0$) with $20\%$ probability.

Because its states are sampled randomly according to learned probabilities, a Boltzmann machine is a **stochastic neural network**.

### Visible and Hidden Units

A Boltzmann machine splits its neurons into two functional groups:

- **Visible units ($v = (v_1, \ldots, v_m)$):** The observed interface to the data. When modelling $4 \times 4$ binary images of digits, for example, each of the $16$ pixels is one visible unit ($v_i \in \{0, 1\}$).
- **Hidden units ($h = (h_1, \ldots, h_n)$):** Internal latent units not given in the training data. During training, hidden units automatically discover useful statistical features — such as horizontal strokes, vertical strokes, curves, or loops — that explain why certain visible units turn ON together.

> Visible units represent what we observe in the data; hidden units represent the latent features the network discovers to explain higher-order correlations among those visible units.

### Weights, Biases, and Temperature

Connections between units are symmetric ($w_{ij} = w_{ji}$, with no self-connections $w_{ii} = 0$) and control how units influence one another:

- **Positive weight ($w_{ij} > 0$):** encourages units $i$ and $j$ to be active together.
- **Negative weight ($w_{ij} < 0$):** discourages units $i$ and $j$ from being active together.
- **Zero weight ($w_{ij} = 0$):** no direct interaction.
- **Biases ($a_i$ for visible, $b_j$ for hidden):** control each neuron's baseline tendency to be ON even with zero input from other units.

A stochastic unit $s_i$ fires with probability determined by its net input $\text{net}_i = \sum_j w_{ij} s_j + b_i$ and a **temperature parameter** $T > 0$:

$$P(s_i = 1) = \sigma\!\left(\frac{\text{net}_i}{T}\right) = \frac{1}{1 + e^{-\text{net}_i / T}}$$

| Temperature | Effect on $\sigma(\text{net}_i / T)$ | Network behaviour |
|---|---|---|
| $T \to 0$ | Approaches a hard step function | Deterministic firing ($\text{net}_i > 0 \Rightarrow 1$); settles into a single state |
| $T = 1$ | Standard sigmoid | Balanced stochastic sampling (used during training) |
| $T \to \infty$ | Approaches $0.5$ for all $\text{net}_i$ | Purely random uniform exploration regardless of weights |

> Temperature controls the exploration–exploitation tradeoff in state space: high $T$ explores broadly across configurations, while low $T$ concentrates probability on the lowest-energy states.

---

## Part 2: Energy Function and the Boltzmann Distribution

Instead of propagating signals forward layer by layer, a Boltzmann machine assigns a scalar **energy** to every possible joint configuration of its neurons $(v, h)$. Think of energy as a compatibility score: arrangements of ON/OFF states that match what the network has learned get **low energy**; incompatible arrangements get **high energy**.

### Energy Function

For a general network with state vector $s = (s_1, \ldots, s_N)$ and symmetric weights ($w_{ij} = w_{ji}$, $w_{ii} = 0$), the energy is:

$$E(s) = -\sum_{i < j} w_{ij} s_i s_j - \sum_i b_i s_i$$

When units are partitioned into visible units $v$ and hidden units $h$ — and intra-layer connections ($v$–$v$ and $h$–$h$) are omitted, as in a Restricted Boltzmann Machine (Part 4) — the energy takes the clean bipartite form:

$$E(v, h) = -\sum_{i, j} w_{ij} v_i h_j - \sum_i a_i v_i - \sum_j b_j h_j$$

Breaking this down term by term makes the minus signs intuitive:

1. **Visible–hidden interaction ($-\sum_{i,j} w_{ij} v_i h_j$):** Because $v_i, h_j \in \{0, 1\}$, the product $v_i h_j$ equals $1$ **only when both units are ON** and $0$ otherwise. When $w_{ij} > 0$ and both are ON, $-w_{ij} v_i h_j$ is negative — lowering the energy.
2. **Visible biases ($-\sum_i a_i v_i$):** A positive bias $a_i > 0$ lowers energy whenever $v_i = 1$.
3. **Hidden biases ($-\sum_j b_j h_j$):** A positive bias $b_j > 0$ lowers energy whenever $h_j = 1$.

*(In a full Boltzmann machine, two additional sums — $-\sum_{i<k} u_{ik} v_i v_k$ and $-\sum_{j<l} c_{jl} h_j h_l$ — account for connections within the visible and hidden layers.)*

### The Boltzmann Distribution

To convert energies into probabilities, statistical physics uses the **Boltzmann distribution**:

$$P(v, h) = \frac{e^{-E(v, h) / T}}{Z}, \qquad Z = \sum_{v, h} e^{-E(v, h) / T}$$

Here $e^{-E(v, h)/T}$ turns every energy into a strictly positive score (at $T = 1$, $E = -3 \Rightarrow e^3 \approx 20.086$, whereas $E = +2 \Rightarrow e^{-2} \approx 0.135$), and the **partition function** $Z$ sums those scores over every possible configuration so that all probabilities sum to $1$.

> Lower energy means exponentially higher probability, yet higher-energy states still retain non-zero probability. That stochastic spread is why the Boltzmann machine is a generative probability distribution rather than a deterministic lookup table.

### Worked Example

Consider a minimal network with $2$ visible units $(v_1, v_2)$, $1$ hidden unit $(h_1)$, weights $w_{11} = 1.0$ ($v_1$–$h_1$) and $w_{21} = 0.5$ ($v_2$–$h_1$), zero biases ($a = 0, b = 0$), and $T = 1$.

There are $2^3 = 8$ possible configurations. Evaluating $E(v, h) = -w_{11} v_1 h_1 - w_{21} v_2 h_1$, $e^{-E}$, and $P(v, h) = e^{-E} / Z$:

| State $(v_1, v_2, h_1)$ | $E(v, h)$ | $e^{-E(v, h)}$ | $P(v, h) = e^{-E} / Z$ |
|---|---|---|---|
| $(0, 0, 0)$ | $0.0$ | $1.0000$ | $0.0722$ |
| $(0, 0, 1)$ | $0.0$ | $1.0000$ | $0.0722$ |
| $(0, 1, 0)$ | $0.0$ | $1.0000$ | $0.0722$ |
| $(0, 1, 1)$ | $-0.5$ | $1.6487$ | $0.1191$ |
| $(1, 0, 0)$ | $0.0$ | $1.0000$ | $0.0722$ |
| $(1, 0, 1)$ | $-1.0$ | $2.7183$ | $0.1963$ |
| $(1, 1, 0)$ | $0.0$ | $1.0000$ | $0.0722$ |
| $(1, 1, 1)$ | $-1.5$ | $4.4817$ | $0.3236$ |

Summing the third column gives the partition function:

$$Z = 5(1.0000) + 1.6487 + 2.7183 + 4.4817 = 13.8487$$

Configuration $(1, 1, 1)$ has the lowest energy ($-1.5$) and therefore the highest probability ($32.36\%$), while all other configurations still retain small positive probability.

---

## Part 3: Generative Learning — Positive and Negative Phases

The Boltzmann machine defines a probability distribution over observed data $v$ by marginalising out the hidden units:

$$P(v) = \sum_h P(v, h) = \frac{\sum_h e^{-E(v, h)}}{Z}$$

Training adjusts the weights and biases so that the model's distribution $P(v)$ matches the empirical distribution of the training dataset — raising the probability of training patterns (lowering their energy) and suppressing spurious patterns elsewhere.

### Deriving the Contrastive Learning Rule

Maximising the log-likelihood $\log P(v) = \log \sum_h e^{-E(v, h)} - \log \sum_{v', h'} e^{-E(v', h')}$ by gradient ascent differentiates two terms:

$$\frac{\partial \log P(v)}{\partial w_{ij}} = \underbrace{\langle v_i h_j \rangle_{\text{data}}}_{\text{from } \log \sum_h e^{-E(v,h)}} - \underbrace{\langle v_i h_j \rangle_{\text{model}}}_{\text{from } \log Z}$$

This yields the **contrastive Hebbian learning rule** for weights and biases:

$$\Delta w_{ij} = \eta \left( \langle v_i h_j \rangle_{\text{data}} - \langle v_i h_j \rangle_{\text{model}} \right)$$

$$\Delta a_i = \eta \left( \langle v_i \rangle_{\text{data}} - \langle v_i \rangle_{\text{model}} \right), \qquad \Delta b_j = \eta \left( \langle h_j \rangle_{\text{data}} - \langle h_j \rangle_{\text{model}} \right)$$

Each update compares two distinct phases:

- **Positive phase (data phase):** Clamp the visible units $v$ to an actual training example and let the hidden units sample according to $P(h \mid v)$. Measure $\langle v_i h_j \rangle_{\text{data}}$ — how often $v_i$ and $h_j$ are ON together when real data is present.
- **Negative phase (model phase):** Unclamp $v$ and let both visible and hidden units run freely until sampling from the model's own distribution $P(v, h)$. Measure $\langle v_i h_j \rangle_{\text{model}}$ — how often they co-activate in the model's free "fantasies".

| Comparison | Weight update $\Delta w_{ij}$ | Intuition |
|---|---|---|
| $\langle v_i h_j \rangle_{\text{data}} > \langle v_i h_j \rangle_{\text{model}}$ | Increase $w_{ij}$ ($\Delta w_{ij} > 0$) | Strengthen co-activation observed in data but under-represented by model |
| $\langle v_i h_j \rangle_{\text{data}} < \langle v_i h_j \rangle_{\text{model}}$ | Decrease $w_{ij}$ ($\Delta w_{ij} < 0$) | Suppress spurious co-activation hallucinated too often by model |
| $\langle v_i h_j \rangle_{\text{data}} = \langle v_i h_j \rangle_{\text{model}}$ | Unchanged ($\Delta w_{ij} = 0$) | Model statistics already match the data for this pair |

### Intuition Example

Suppose across $4$ observations in the positive phase, $(v_i, h_j)$ are both $1$ three times ($(1,1), (1,0), (1,1), (1,1)$), giving $\langle v_i h_j \rangle_{\text{data}} = 3/4 = 0.75$. In the negative phase, the free-running model activates them together only once out of $4$ steps, giving $\langle v_i h_j \rangle_{\text{model}} = 1/4 = 0.25$. With $\eta = 0.1$:

$$\Delta w_{ij} = 0.1\,(0.75 - 0.25) = +0.05$$

The positive update lowers the energy of joint $(v_i = 1, h_j = 1)$ configurations so the model generates that co-occurrence more often.

### Why the Full Boltzmann Machine Is Intractable

Computing $\langle v_i h_j \rangle_{\text{model}}$ exactly requires summing over all $2^{m+n}$ configurations in $Z$, which is exponentially impossible for real inputs. Even approximating it by **Gibbs sampling** is slow in a full Boltzmann machine: because hidden units are coupled to other hidden units and visible units to other visible units, units cannot be updated in parallel. Reaching thermal equilibrium can require an exponential number of sequential single-unit steps.

---

## Part 4: Restricted Boltzmann Machine and Contrastive Divergence

To make learning practical, the **Restricted Boltzmann Machine (RBM)** removes all connections within the visible layer and all connections within the hidden layer, leaving a **bipartite graph** with only visible–hidden weights $w_{ij}$.

The diagram below contrasts the dense intra-layer couplings of a full Boltzmann machine with the clean bipartite structure of an RBM.

![Full Boltzmann machine vs Restricted Boltzmann machine — removing intra-layer connections](images/bm_vs_rbm.png)

### Conditional Independence

Because no hidden unit connects to any other hidden unit, once $v$ is fixed every hidden unit depends **only** on $v$. Similarly, once $h$ is fixed every visible unit depends **only** on $h$. Both conditional distributions factorise completely:

$$P(h \mid v) = \prod_{j=1}^{n} P(h_j \mid v), \qquad P(h_j = 1 \mid v) = \sigma\!\left(\sum_{i=1}^{m} w_{ij} v_i + b_j\right)$$

$$P(v \mid h) = \prod_{i=1}^{m} P(v_i \mid h), \qquad P(v_i = 1 \mid h) = \sigma\!\left(\sum_{j=1}^{n} w_{ij} h_j + a_i\right)$$

This makes the positive phase exact and embarrassingly parallel: all $n$ hidden units can be computed in one matrix–vector multiply $W^T v + b$.

### Contrastive Divergence (CD-$k$)

Although computing $\langle v_i h_j \rangle_{\text{model}}$ at equilibrium remains intractable, **Contrastive Divergence** (Hinton, 2002) replaces the infinite Gibbs chain with just $k$ alternating parallel steps starting from the training vector $v^{(0)}$:

1. **Positive phase:** Given training sample $v^{(0)}$, compute $P(h \mid v^{(0)})$ in parallel and sample $h^{(0)}$.
2. **$k$ Gibbs steps:** Reconstruct $v^{(1)} \sim P(v \mid h^{(0)})$, re-infer $h^{(1)} \sim P(h \mid v^{(1)})$, and repeat $k$ times to obtain $(v^{(k)}, h^{(k)})$.
3. **Update parameters:**
   $$\Delta w_{ij} = \eta\left(v_i^{(0)} h_j^{(0)} - v_i^{(k)} h_j^{(k)}\right), \qquad \Delta a_i = \eta\left(v_i^{(0)} - v_i^{(k)}\right), \qquad \Delta b_j = \eta\left(h_j^{(0)} - h_j^{(k)}\right)$$

In practice, **$k = 1$ (CD-1)** is usually sufficient: even one reconstruction step points the weights in a direction that lowers energy around real data and raises energy on immediate neighbours.

The diagram below traces the three stages of one CD-1 update step.

![CD-1 training — positive phase, negative phase, weight update](images/cd1_training.png)

> CD-1 does not follow the exact log-likelihood gradient, because $v^{(1)}$ is only one step away from the data rather than drawn from equilibrium. Yet it works well in practice because one step already reveals where the model wants to drift away from the training manifold.

### Worked Example — CD-1 Update

Take a $2$-visible, $1$-hidden RBM with $w_{11} = 0.5$, $w_{21} = 0.3$, all biases $0$, learning rate $\eta = 0.1$, and training example $v^{(0)} = (1, 0)$. Using expectations directly (mean-field step):

1. **Positive phase ($v^{(0)} = (1, 0)$):**
   $$\text{net}_{h_1} = 0.5(1) + 0.3(0) = 0.5 \quad\Rightarrow\quad P(h_1 = 1 \mid v^{(0)}) = \sigma(0.5) = \frac{1}{1 + e^{-0.5}} = 0.6225$$
   $$\langle v_1 h_1 \rangle_{\text{data}} = 1 \times 0.6225 = 0.6225, \qquad \langle v_2 h_1 \rangle_{\text{data}} = 0 \times 0.6225 = 0.0000$$

2. **Negative phase ($1$-step reconstruction $\hat{v}$, then $\tilde{h}_1$):**
   Using $h_1^{(0)} = 0.6225$:
   $$P(v_1 = 1 \mid h_1^{(0)}) = \sigma(0.5 \times 0.6225) = \sigma(0.3113) = 0.5772$$
   $$P(v_2 = 1 \mid h_1^{(0)}) = \sigma(0.3 \times 0.6225) = \sigma(0.1868) = 0.5465$$
   Re-inferring the hidden probability from $\hat{v} = (0.5772, 0.5465)$:
   $$\text{net}_{\tilde{h}_1} = 0.5(0.5772) + 0.3(0.5465) = 0.2886 + 0.1640 = 0.4526 \quad\Rightarrow\quad P(\tilde{h}_1 = 1 \mid \hat{v}) = \sigma(0.4526) = 0.6113$$
   *(Without intermediate rounding, $P(\tilde{h}_1 = 1 \mid \hat{v}) = 0.6112$.)*
   $$\langle v_1 h_1 \rangle_{\text{model}} = 0.5772 \times 0.6113 = 0.3528, \qquad \langle v_2 h_1 \rangle_{\text{model}} = 0.5465 \times 0.6113 = 0.3341$$

3. **CD-1 weight updates:**
   $$\Delta w_{11} = 0.1(0.6225 - 0.3528) = +0.0270 \quad\Rightarrow\quad w_{11} \leftarrow 0.5 + 0.0270 = 0.5270$$
   $$\Delta w_{21} = 0.1(0.0000 - 0.3341) = -0.0334 \quad\Rightarrow\quad w_{21} \leftarrow 0.3 - 0.0334 = 0.2666$$

Weight $w_{11}$ increases because $v_1 = 1$ appeared in the training data, while $w_{21}$ decreases because the model assigned too much probability to $v_2 = 1$.

---

## Part 5: Deep Belief Networks, Variants, and Applications

### Greedy Layer-Wise Pre-Training

Before 2006, training deep neural networks with standard sigmoid activations and random weights failed due to vanishing gradients (**Note 06**). Hinton, Osindero, and Teh (2006) showed that stacking RBMs into a **Deep Belief Network (DBN)** bypassed this barrier through **greedy layer-wise pre-training**:

1. **Train $\text{RBM}_1$** on raw unlabelled data $v$ via CD-1 to learn first-layer features $h^{(1)}$ ($W^{(1)}$).
2. **Freeze $\text{RBM}_1$**, treat $h^{(1)} = P(h^{(1)} = 1 \mid v)$ as input data, and **train $\text{RBM}_2$** to learn higher-level features $h^{(2)}$ ($W^{(2)}$). Repeat for as many layers as desired.
3. **Fine-tune end-to-end:** Add a supervised output head on top and fine-tune all pre-trained weights jointly with backpropagation on labelled data $(v, y)$.

The diagram below illustrates this two-stage process from layer-by-layer unsupervised pre-training to joint supervised fine-tuning.

![Deep Belief Network — greedy layer-wise pre-training and end-to-end fine-tuning](images/dbn_pretraining.png)

### Variants: DBN vs Deep Boltzmann Machine (DBM)

- **Deep Belief Network (DBN):** A hybrid model whose top two layers form an undirected RBM while lower layers have top-down directed connections after pre-training.
- **Deep Boltzmann Machine (DBM):** Keeps undirected, bidirectional connections between all adjacent hidden layers throughout training, allowing top-down and bottom-up inference simultaneously — at higher computational cost.

### Applications and Modern Context

RBMs and Boltzmann machines were historically applied to **collaborative filtering** (notably Netflix Prize movie recommendations, predicting missing ratings as visible units), **unsupervised feature learning**, **dimensionality reduction**, and **combinatorial optimisation**.

In modern deep learning pipelines, greedy RBM pre-training is rarely needed because ReLU activations (**Note 04**), Xavier/He initialisation (**Note 10**), batch normalisation (**Note 11**), and residual connections (**Note 21**) allow deep networks to train directly from random weights — while the generative density-modelling ideas pioneered by Boltzmann machines evolved into **VAEs** (**Note 30**), **GANs** (**Note 31**), and diffusion models.

> DBNs proved that deep architectures could learn rich hierarchical features, launching the modern deep learning era even though better initialisation and normalisation later replaced layer-wise pre-training.

---

## Summary

- A Boltzmann machine uses stochastic binary neurons ($0$ or $1$) firing with probability $P(s_i = 1) = \sigma(\text{net}_i / T)$, where temperature $T$ controls the balance between deterministic settling ($T \to 0$) and random exploration ($T \to \infty$)
- Visible units $v$ represent observed data and hidden units $h$ discover latent statistical features; weights control unit compatibility while biases set baseline firing tendencies
- The energy function $E(v, h)$ assigns lower energy to compatible configurations, and the Boltzmann distribution $P(v, h) = e^{-E(v, h)/T} / Z$ converts energies into probabilities normalised by the partition function $Z$
- Contrastive Hebbian learning updates weights by $\Delta w_{ij} = \eta(\langle v_i h_j \rangle_{\text{data}} - \langle v_i h_j \rangle_{\text{model}})$, strengthening data co-activations in the positive phase and weakening model hallucinations in the negative phase
- Full Boltzmann machines are intractable due to intra-layer connections requiring slow sequential Gibbs sampling; the **Restricted Boltzmann Machine (RBM)** removes within-layer links to form a bipartite graph
- In an RBM, hidden units are conditionally independent given $v$ (and vice versa), enabling fast parallel updates and practical training with $k$-step **Contrastive Divergence (`CD-1`)**
- Stacking RBMs via greedy layer-wise unsupervised pre-training builds a **Deep Belief Network (DBN)** that bypassed early vanishing-gradient limits before ReLU, Xavier/He initialisation, and batch normalisation made end-to-end training standard
