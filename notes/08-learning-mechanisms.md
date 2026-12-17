# 08 — Learning Mechanisms: Hebbian, Competitive, Boltzmann

---

## Part 1: Why These Mechanisms Matter

Everything covered so far — the perceptron, the MLP, backpropagation — belongs to one paradigm: **supervised learning with an error signal**. The network makes a prediction, compares it to a known target label, and adjusts weights to reduce the difference.

That paradigm is powerful, but it requires labelled data: someone must supply the correct answer for every training example.

The three learning mechanisms in this note operate **without labels**. They are **unsupervised** — they discover structure, prototypes, and probability distributions directly from raw inputs. They predate backpropagation (dominating neural network research in the 1970s and 1980s), yet their core ideas still power modern architectures today.

| Paradigm | Input | Learning signal | Goal |
|---|---|---|---|
| **Supervised learning** | Input $x$ + target label $y$ | Error $(y - \hat{y})$ | Predict accurate outputs |
| **Unsupervised learning** | Input $x$ only | Internal structure / co-occurrence / energy | Discover clusters, features, or data distribution |

---

## Part 2: Hebbian Learning

### The Biological Principle

In 1949, Donald Hebb proposed a theory of synaptic plasticity based on how biological neurons strengthen connections:

> *"When an axon of cell A is near enough to excite cell B and repeatedly or persistently takes part in firing it, some growth process or metabolic change takes place in one or both cells such that A's efficiency, as one of the cells firing B, is increased."*

Simplified: **neurons that fire together, wire together**. If input neuron $i$ and output neuron $j$ repeatedly activate at the same time, the weight connecting them should strengthen; if either is inactive, the weight should not grow.

### The Hebbian Learning Rule

$$\Delta w_{ij} = \eta \, x_i \, y_j$$

where $w_{ij}$ is the weight from input unit $i$ to output unit $j$, $x_i$ is the activation of input $i$, $y_j$ is the activation of output $j$, and $\eta > 0$ is the learning rate.

#### Worked Example — Hebbian Update

Consider two input units ($x_1 = 1,\ x_2 = 0$), one output unit firing ($y = 1$), and $\eta = 0.1$:

$$\Delta w_1 = 0.1 \times 1 \times 1 = +0.1 \qquad \text{(strengthens } w_1\text{)}$$

$$\Delta w_2 = 0.1 \times 0 \times 1 = 0 \qquad (w_2 \text{ unchanged})$$

If inputs with $x_1 = 1$ repeatedly make the output fire, $w_1$ grows large while $w_2$ stays small — the neuron becomes selective for patterns where $x_1$ is active.

### What Hebbian Learning Captures

Hebbian learning detects **co-occurrence** across features. If $x_1$ and $x_3$ frequently turn ON together when the output responds, $w_1$ and $w_3$ both grow large, turning the neuron into a detector for the $(x_1, x_3)$ correlation pattern.

### The Instability Problem and Stabilisation

Pure Hebbian learning has a critical flaw: **weights grow without bound**. Presenting a pattern $(x_1 = 1, y = 1)$ with $\eta = 0.1$ adds $+0.1$ every time: $w_1$ reaches $1.0$ after $10$ steps, $10.0$ after $100$ steps, and diverges toward infinity.

Two classical modifications keep weights bounded:

1. **Oja's Rule:** adds a weight-decay term proportional to $y_j^2 w_{ij}$, keeping the weight vector's norm near $1$ and converging to the **first principal component** (online PCA):
   $$\Delta w_{ij} = \eta \, y_j \left(x_i - y_j w_{ij}\right)$$
2. **BCM Rule (Bienenstock–Cooper–Munro):** introduces a sliding activity threshold $\theta_M$ that adapts to recent firing rates — strengthening weights when $y_j > \theta_M$ and weakening them when $y_j < \theta_M$.

#### Worked Example — Oja's Rule

Let $w = [0.50,\ 0.50]^T$, $x = [1.0,\ 0.0]^T$, and $\eta = 0.2$, with linear output $y = w^T x$:

1. **Output:** $y = 0.50(1.0) + 0.50(0.0) = 0.50$
2. **Weight updates:**
   $$\Delta w_1 = 0.2 \times 0.50 \times (1.0 - 0.50 \times 0.50) = 0.10 \times 0.75 = +0.075$$
   $$\Delta w_2 = 0.2 \times 0.50 \times (0.0 - 0.50 \times 0.50) = 0.10 \times (-0.25) = -0.025$$
3. **New weights:** $w_{\text{new}} = [0.575,\ 0.475]^T$. Notice how Oja's decay term shrinks the inactive input's weight $w_2$ toward zero while aligning $w$ toward the active input direction $[1, 0]$.

---

## Part 3: Competitive Learning

### The Winner-Takes-All Principle

In Hebbian learning, many output neurons can activate and update simultaneously. **Competitive learning** adds rivalry: for each input $x$, **only one output neuron wins** and updates its weights, while all losing neurons remain unchanged (**winner-takes-all**, WTA):

1. Present input vector $x$.
2. Measure similarity (or Euclidean distance) between $x$ and every neuron's weight vector $w_j$.
3. Select the single winning neuron $j^*$ closest to $x$:
   $$j^* = \arg\min_j \|x - w_j\|_2 \qquad \left(\text{or } \arg\max_j \, w_j^T x \text{ for normalised vectors}\right)$$
4. Move **only** the winner's weights toward $x$:
   $$\Delta w_{j^*} = \eta \left(x - w_{j^*}\right), \qquad \Delta w_j = 0 \text{ for all } j \neq j^*$$

### What Competitive Learning Discovers

Each neuron's weight vector $w_j$ becomes a **prototype** — converging toward the centroid of the cluster of inputs on which neuron $j$ wins. Competitive learning with Euclidean distance is mathematically the **online (one-sample-at-a-time) version of $k$-means clustering**, partitioning the input space into Voronoi regions with no labels.

The diagram below shows randomly placed prototypes before training (left) and converged prototypes sitting at cluster centroids after competitive learning (right).

![Competitive Learning — Winner-Takes-All Clustering](images/competitive_learning.png)

#### Worked Example — Winner-Takes-All Update

Suppose two output neurons have prototypes $w_1 = [0.0,\ 1.0]^T$ and $w_2 = [2.0,\ 2.0]^T$, learning rate $\eta = 0.5$, and input $x = [1.0,\ 0.5]^T$:

1. **Compare squared distances to $x$:**
   $$\|x - w_1\|_2^2 = (1.0 - 0.0)^2 + (0.5 - 1.0)^2 = 1.00 + 0.25 = 1.25$$
   $$\|x - w_2\|_2^2 = (1.0 - 2.0)^2 + (0.5 - 2.0)^2 = 1.00 + 2.25 = 3.25$$
2. **Select winner:** Neuron $1$ has the smaller distance ($1.25 < 3.25$), so $j^* = 1$.
3. **Update winner only:**
   $$w_1^{\text{new}} = \begin{bmatrix} 0.0 \\ 1.0 \end{bmatrix} + 0.5 \left( \begin{bmatrix} 1.0 \\ 0.5 \end{bmatrix} - \begin{bmatrix} 0.0 \\ 1.0 \end{bmatrix} \right) = \begin{bmatrix} 0.0 \\ 1.0 \end{bmatrix} + \begin{bmatrix} 0.50 \\ -0.25 \end{bmatrix} = \begin{bmatrix} 0.50 \\ 0.75 \end{bmatrix}$$
   Neuron $2$ stays unchanged at $w_2 = [2.0,\ 2.0]^T$.

### Soft Competition

Hard winner-takes-all can leave poorly initialised neurons that never win (**dead neuron problem**, analogous to dying ReLU in **Note 04**). **Soft competition** solves this by letting neighbours of the winner also update, scaled down by distance from the winner — the core mechanism of **Kohonen's Self-Organising Map (SOM)** in **Note 17**.

---

## Part 4: Boltzmann Learning

### Energy-Based Thinking

Hebbian and competitive learning use local update rules, which limits what distributions they can capture. **Boltzmann learning** instead defines a **global scalar energy function** over all neuron states and shapes the energy landscape so that **low-energy states correspond to patterns seen in the training data**.

The plot below illustrates a conceptual energy landscape with low-energy valleys acting as preferred stable states and high-energy peaks avoided by the network.

![Energy landscape — stable states as low-energy valleys](images/energy_landscape.png)

### The Boltzmann Machine

A **Boltzmann machine** consists of **stochastic binary neurons** ($0$ or $1$) that fire probabilistically rather than deterministically, split into:

- **Visible units ($v$):** observed data variables (e.g. pixel intensities).
- **Hidden units ($h$):** internal latent units that discover hidden features (e.g. strokes, curves, correlations) not explicitly given in the data.

In a general Boltzmann machine, units can connect both across layers and within the same layer. When within-layer connections ($v$–$v$ and $h$–$h$) are removed — forming a **Restricted Boltzmann Machine (RBM)**, studied in full in **Note 16** — the energy simplifies to:

$$E(v, h) = -\sum_{i,j} w_{ij} v_i h_j - \sum_i a_i v_i - \sum_j b_j h_j$$

where $w_{ij}$ is the symmetric weight between visible unit $i$ and hidden unit $j$, $a_i$ is the bias of visible unit $i$, and $b_j$ is the bias of hidden unit $j$.

Lower energy means higher probability under the **Boltzmann distribution**:

$$P(v, h) = \frac{e^{-E(v, h)}}{Z}, \qquad Z = \sum_{v, h} e^{-E(v, h)}$$

where the partition function $Z$ sums over all possible states so probabilities sum to $1$.

#### Worked Example — Energy and Probability

Take a tiny $2$-unit network with $1$ visible unit $v_1$ and $1$ hidden unit $h_1$, weight $w_{11} = 1.0$, and zero biases ($a_1 = b_1 = 0$):

| State $(v_1, h_1)$ | Energy $E = -w_{11} v_1 h_1$ | $e^{-E}$ | Probability $P = e^{-E}/Z$ |
|---|---|---|---|
| $(0, 0)$ | $0.0$ | $1.0000$ | $0.1749$ |
| $(0, 1)$ | $0.0$ | $1.0000$ | $0.1749$ |
| $(1, 0)$ | $0.0$ | $1.0000$ | $0.1749$ |
| $(1, 1)$ | $-1.0$ | $2.7183$ | $0.4754$ |

Here $Z = 1 + 1 + 1 + 2.7183 = 5.7183$. Because $w_{11} > 0$, the joint active state $(1, 1)$ has the lowest energy ($-1.0$) and receives nearly half the total probability ($47.54\%$).

### Contrastive Learning Rule and Intractability

To match the model distribution $P(v) = \sum_h P(v, h)$ to the training data, weights update by comparing two expectations:

$$\Delta w_{ij} = \eta \left( \langle v_i h_j \rangle_{\text{data}} - \langle v_i h_j \rangle_{\text{model}} \right)$$

- **Positive phase ($\langle v_i h_j \rangle_{\text{data}}$):** clamp $v$ to training data and measure how often $v_i$ and $h_j$ co-activate. If $\langle v_i h_j \rangle_{\text{data}} > \langle v_i h_j \rangle_{\text{model}}$, $w_{ij}$ increases.
- **Negative phase ($\langle v_i h_j \rangle_{\text{model}}$):** let the network run freely with no data clamped and measure co-activations in its own samples. If $\langle v_i h_j \rangle_{\text{model}} > \langle v_i h_j \rangle_{\text{data}}$, $w_{ij}$ decreases to suppress spurious patterns.

Notice the rule is Hebbian in structure — a difference of two Hebbian correlation terms — where the negative term acts as a self-balancing brake that prevents unbounded weight growth. Computing $\langle v_i h_j \rangle_{\text{model}}$ exactly requires long **Gibbs sampling** chains to thermal equilibrium, which is intractable in a full Boltzmann machine and motivates the RBM and Contrastive Divergence in **Note 16**.

---

## Part 5: Comparing All Three Against the Perceptron Rule

| Property | Hebbian | Competitive | Boltzmann |
|---|---|---|---|
| **Learning signal** | Co-activation ($x_i y_j$) | Distance to input ($x - w_{j^*}$) | Data vs. model statistics |
| **Supervision** | Unsupervised | Unsupervised | Unsupervised |
| **Update scope** | Local (each synapse) | Local (winner neuron only) | Global (energy landscape) |
| **What it learns** | Correlations / PCA (Oja) | Cluster prototypes | Joint probability distribution |
| **Stability** | Unbounded unless normalised | Stable | Stable (with RBM approximation) |
| **Biological basis** | Strong | Moderate | Weak |

The perceptron rule (**Note 02**), $\Delta w_i = \eta (y - \hat{y}) x_i$, **requires a labelled target $y$** — without an external error $(y - \hat{y})$, no weight changes. All three rules in this note extract their update signal directly from the input data itself.

---

## Part 6: Where Each Appears in Modern Networks

Far from being obsolete, these three mechanisms reappear across modern deep learning:

- **Hebbian learning:**
  - **Hopfield networks** (**Note 15**): construct the weight matrix as a sum of outer products of stored patterns — pure one-shot Hebbian storage.
  - **Self-supervised learning:** contrastive methods (such as SimCLR and CLIP) pull representations of co-occurring views together while pushing unrelated pairs apart.
  - **Attention mechanisms** (**Note 27**): query–key dot products measure similarity/co-occurrence between tokens, assigning high weights where queries and keys align.
- **Competitive learning:**
  - **$k$-means and vector quantisation:** direct mathematical equivalent (used in VQ-VAE codebooks).
  - **Self-Organising Maps** (**Note 17**): soft competition arranged on a $2\text{D}$ topological grid.
  - **Softmax output layers and sparse coding:** soft competition where the highest-scoring unit dominates while suppressed units shrink.
- **Boltzmann learning:**
  - **RBMs and Deep Belief Networks** (**Note 16**): tractable bipartite energy models and historical layer-wise pre-training.
  - **Latent-variable & energy-based generative models** (**Note 30**, **Note 31**): hidden latent representations ($z$), energy/score-based diffusion models, and contrastive objectives all trace back to Boltzmann machines.

> These three unsupervised mechanisms are not merely historical predecessors to backpropagation — they introduce correlation learning, prototype competition, and energy-based latent modelling, the building blocks of modern generative and self-supervised systems.

---

## Summary

- Hebbian, competitive, and Boltzmann learning are unsupervised mechanisms that extract structure directly from data without labelled targets, unlike the perceptron rule which relies on an error signal
- Hebbian learning ($\Delta w_{ij} = \eta x_i y_j$) strengthens weights between co-occurring activations; Oja's rule adds a decay term $-\eta y_j^2 w_{ij}$ to keep weights bounded and extract principal components
- Competitive learning uses winner-takes-all updates ($\Delta w_{j^*} = \eta(x - w_{j^*})$) so prototypes converge to cluster centroids, equivalent to online $k$-means; soft competition avoids dead neurons and leads to SOMs (**Note 17**)
- Boltzmann learning assigns a scalar energy $E(v, h)$ to configurations and learns $P(v, h) = e^{-E(v,h)}/Z$ via contrastive updates $\Delta w_{ij} = \eta(\langle v_i h_j \rangle_{\text{data}} - \langle v_i h_j \rangle_{\text{model}})$ (**Note 16**)
- All three ideas persist in modern deep learning: Hebbian outer products in Hopfield networks and attention (**Note 15**, **Note 27**), competitive clustering in SOMs and softmax, and energy/latent variables in VAEs and modern generative models (**Note 30**)
