# 17 — Kohonen's Self-Organising Map

---

## Part 1: The Problem — Topology-Preserving Dimensionality Reduction

High-dimensional data has geometric structure: inputs that lie close together in the original space should remain close in any faithful low-dimensional summary. The challenge is to compress high-dimensional data onto a simple $2\text{D}$ map while **preserving neighbourhood relationships**.

**Note 08** introduced competitive learning: a winner-takes-all rule where only the neuron closest to an input updates its weights toward that input. Over many examples, neurons converge to cluster centroids, just like $k$-means. However, competitive learning discards all spatial arrangement among the output neurons — two neurons that win on very similar inputs might sit at opposite ends of the output layer.

The **Self-Organising Map (SOM)**, introduced by Teuvo Kohonen in 1982, extends competitive learning with one crucial rule: **neurons that sit close together on the output grid should learn to represent similar inputs**. The result is a **topology-preserving projection** of the input space onto a low-dimensional grid.

| Method | Who updates per input | Map structure | Result |
|---|---|---|---|
| **Competitive learning** | Winner neuron only | Unordered set of neurons | Cluster prototypes; no spatial order |
| **Kohonen SOM** | Winner (BMU) + grid neighbours | $1\text{D}$ line or $2\text{D}$ grid | Ordered topographic map preserving input similarity |

> The SOM does not just cluster data — it organises the clusters. Inputs that are close in the original high-dimensional space map to neurons that sit close together on the $2\text{D}$ grid.

---

## Part 2: SOM Architecture

A SOM consists of two layers:

- **Input layer:** $n$ input units carrying the input vector $\mathbf{x} \in \mathbb{R}^n$ directly to the map (no weights or hidden computation in this layer).
- **Map (output) layer:** $N$ neurons arranged on a $2\text{D}$ lattice (or $1\text{D}$ line). Each map neuron $j$ has:
  - a fixed **grid coordinate** $\mathbf{r}_j$ (e.g. $(\text{row}, \text{col})$ on the lattice), and
  - a learnable **weight vector** (prototype) $\mathbf{w}_j \in \mathbb{R}^n$ living in the **same $n$-dimensional space** as the input $\mathbf{x}$.

Every input dimension connects to every map neuron, while **there are no weighted connections between map neurons**. The grid exists solely to define which neurons are neighbours during weight updates.

The diagram below shows a $4 \times 5$ map grid receiving a $2\text{D}$ input vector: the winning neuron (BMU) is highlighted in red, with its $d = 1$ and $d = 2$ grid neighbours shaded in decreasing intensity.

![SOM architecture — input vector, 2D map grid, BMU and neighbourhood](images/som_architecture.png)

Before training, the weight vectors $\mathbf{w}_j$ are randomly scattered across input space with no spatial order. After training, they unfold smoothly to tile the data manifold so that adjacent grid neurons hold similar prototype vectors.

---

## Part 3: Winner-Takes-All — The Best Matching Unit

When an input $\mathbf{x} \in \mathbb{R}^n$ arrives, the SOM finds the **Best Matching Unit (BMU)** — the map neuron whose prototype $\mathbf{w}_j$ is closest to $\mathbf{x}$ in **input space**:

$$j^* = \underset{j}{\arg\min} \; \|\mathbf{x} - \mathbf{w}_j\|_2$$

The comparison uses Euclidean distance in $\mathbb{R}^n$. The BMU is the single prototype that best matches the current input.

### Worked Example — Finding the BMU

Consider a $1\text{D}$ map of $3$ neurons ($j = 1, 2, 3$) with $2\text{D}$ weight vectors, and input $\mathbf{x} = (0.7, 0.4)$:

$$\mathbf{w}_1 = (0.2, 0.8), \qquad \mathbf{w}_2 = (0.6, 0.3), \qquad \mathbf{w}_3 = (0.9, 0.1)$$

Compute the Euclidean distance from $\mathbf{x}$ to each neuron:

$$\|\mathbf{x} - \mathbf{w}_1\|_2 = \sqrt{(0.7 - 0.2)^2 + (0.4 - 0.8)^2} = \sqrt{0.25 + 0.16} = \sqrt{0.41} = 0.6403$$

$$\|\mathbf{x} - \mathbf{w}_2\|_2 = \sqrt{(0.7 - 0.6)^2 + (0.4 - 0.3)^2} = \sqrt{0.01 + 0.01} = \sqrt{0.02} = 0.1414$$

$$\|\mathbf{x} - \mathbf{w}_3\|_2 = \sqrt{(0.7 - 0.9)^2 + (0.4 - 0.1)^2} = \sqrt{0.04 + 0.09} = \sqrt{0.13} = 0.3606$$

Neuron $j^* = 2$ has the smallest distance ($0.1414$), so it is the BMU for this input.

---

## Part 4: Neighbourhood Function and Weight Update

Unlike plain competitive learning (**Note 08**), which updates only the winner, the SOM updates **both the BMU and its grid neighbours**, pulling them toward $\mathbf{x}$ in proportion to how close they sit to $j^*$ on the map.

> Be careful not to confuse the two distances in a SOM: **input-space distance** $\|\mathbf{x} - \mathbf{w}_j\|_2$ chooses the BMU $j^*$, whereas **map-grid distance** $d(j, j^*) = \|\mathbf{r}_j - \mathbf{r}_{j^*}\|$ determines the neighbourhood strength $h(j, j^*)$.

### Gaussian Neighbourhood Function

The **Gaussian neighbourhood function** $h(j, j^*)$ assigns an update weight to every neuron $j$ based on its grid distance $d(j, j^*)$ from the BMU $j^*$:

$$h(j, j^*) = \exp\!\left(-\frac{d(j, j^*)^2}{2\sigma^2}\right)$$

where $\sigma > 0$ is the neighbourhood radius:

- At the BMU ($d = 0$): $h(j^*, j^*) = \exp(0) = 1.0$ (full update).
- At nearby grid steps ($d = 1, 2$): $h$ falls smoothly as a Gaussian bell curve.
- Far away ($d \gg \sigma$): $h \to 0$ (distant neurons stay practically unchanged).

The plot below shows $h(d)$ as a function of grid distance for two radii $\sigma$: wide during early ordering and narrow during late convergence.

![Neighbourhood function — Gaussian h(d) vs grid distance at two values of σ](images/som_neighbourhood.png)

### Weight Update Rule

After finding the BMU $j^*$ for input $\mathbf{x}$, every neuron $j$ updates its prototype vector by:

$$\Delta \mathbf{w}_j = \eta \cdot h(j, j^*) \cdot (\mathbf{x} - \mathbf{w}_j), \qquad \mathbf{w}_j \leftarrow \mathbf{w}_j + \Delta \mathbf{w}_j$$

where $\eta$ is the learning rate. Every neuron moves along the vector $(\mathbf{x} - \mathbf{w}_j)$ toward the input, with the BMU moving most and neighbours moving proportionally less.

### Worked Example — Weight Update

Continuing from Part 3 with BMU $j^* = 2$, $\sigma = 1.5$, $\eta = 0.5$, and $1\text{D}$ grid distances $d(1, 2) = 1$, $d(2, 2) = 0$, $d(3, 2) = 1$:

**1. Neighbourhood strengths ($2\sigma^2 = 2 \times 1.5^2 = 4.5$):**

$$h(1, 2) = \exp\!\left(-\frac{1^2}{4.5}\right) = \exp(-0.2222) = 0.8007$$

$$h(2, 2) = \exp(0) = 1.0000$$

$$h(3, 2) = \exp\!\left(-\frac{1^2}{4.5}\right) = \exp(-0.2222) = 0.8007$$

**2. Weight updates for $\mathbf{x} = (0.7, 0.4)$:**

$$\Delta \mathbf{w}_1 = 0.5 \times 0.8007 \times \big((0.7, 0.4) - (0.2, 0.8)\big) = 0.40035 \times (0.5, -0.4) = (0.2002,\ -0.1601)$$

$$\mathbf{w}_1^{\text{new}} = (0.2 + 0.2002,\ 0.8 - 0.1601) = (0.4002,\ 0.6399)$$

$$\Delta \mathbf{w}_2 = 0.5 \times 1.0000 \times \big((0.7, 0.4) - (0.6, 0.3)\big) = 0.5 \times (0.1, 0.1) = (0.0500,\ 0.0500)$$

$$\mathbf{w}_2^{\text{new}} = (0.6 + 0.0500,\ 0.3 + 0.0500) = (0.6500,\ 0.3500)$$

$$\Delta \mathbf{w}_3 = 0.5 \times 0.8007 \times \big((0.7, 0.4) - (0.9, 0.1)\big) = 0.40035 \times (-0.2, 0.3) = (-0.0801,\ 0.1201)$$

$$\mathbf{w}_3^{\text{new}} = (0.9 - 0.0801,\ 0.1 + 0.1201) = (0.8199,\ 0.2201)$$

All three neurons shift toward $\mathbf{x} = (0.7, 0.4)$: the BMU $j=2$ takes the full step $\eta = 0.5$, while immediate neighbours $j=1, 3$ take $80.07\%$ of that step, keeping adjacent grid prototypes coherent.

---

## Part 5: Learning Rate and Neighbourhood Decay

Keeping $\eta$ and $\sigma$ fixed throughout training causes failure at one end or the other: large $\sigma$ and $\eta$ are needed early so a tangled random map can unfold globally, whereas small $\sigma$ and $\eta$ are needed later so individual neurons settle onto fine-grained data prototypes.

### Exponential Decay Schedule

Both $\eta(t)$ and $\sigma(t)$ therefore decay smoothly over $T$ total training steps:

$$\eta(t) = \eta_0 \exp\!\left(-\frac{t}{\tau_\eta}\right), \qquad \sigma(t) = \sigma_0 \exp\!\left(-\frac{t}{\tau_\sigma}\right)$$

where $\tau_\eta$ and $\tau_\sigma$ are decay time constants (commonly $\tau_\sigma = T / \ln(\sigma_0)$ so that $\sigma$ shrinks from $\sigma_0$ down to roughly $1$ grid unit by the end of training).

### The Two Phases of SOM Training

| Phase | Timing | Parameter scale | Effect on the map |
|---|---|---|---|
| **Ordering phase** | Early steps | Large $\eta$ ($0.5$–$1.0$), large $\sigma$ (most of grid) | Broad regions move together; global topology unfolds and untangles |
| **Convergence phase** | Late steps | Small $\eta$ ($0.01$–$0.05$), small $\sigma$ (immediate neighbours) | Local fine-tuning; prototypes settle onto precise cluster centroids |

> The ordering phase establishes global structure; the convergence phase supplies local precision. Skipping ordering leaves the map twisted; keeping $\sigma$ too large prevents fine convergence.

---

## Part 6: What a Trained SOM Represents

### Topographic Map of the Input Space

After training, the SOM forms a **topographic map**: if two inputs are close in the original high-dimensional space ($\mathbf{x}_1 \approx \mathbf{x}_2$), their BMUs sit close together on the $2\text{D}$ grid ($j^*(\mathbf{x}_1) \approx j^*(\mathbf{x}_2)$). Unlike $k$-means — where cluster IDs $3$ and $4$ carry no geometric meaning — spatial proximity on a SOM grid directly encodes similarity in input space.

### The U-Matrix

The **Unified Distance Matrix (U-matrix)** visualises cluster boundaries on a trained SOM by averaging the input-space distance between each neuron $j$ and its immediate grid neighbours $N(j)$:

$$U(j) = \frac{1}{|N(j)|} \sum_{k \in N(j)} \|\mathbf{w}_j - \mathbf{w}_k\|_2$$

- **Low $U(j)$ (light regions):** neighbouring neurons hold nearly identical prototypes — e.g. $\mathbf{w}_A = (0.20, 0.20)$ and $\mathbf{w}_B = (0.25, 0.20)$ give $\|\mathbf{w}_A - \mathbf{w}_B\|_2 = 0.05$, indicating both sit inside the same dense cluster.
- **High $U(j)$ (dark ridges):** neighbouring neurons jump across an empty gap in data space — e.g. $\mathbf{w}_B = (0.25, 0.20)$ and $\mathbf{w}_C = (0.85, 0.80)$ give $\|\mathbf{w}_B - \mathbf{w}_C\|_2 \approx 0.85$, revealing a natural cluster boundary.

### Practical Uses

- **High-dimensional visualisation:** project complex datasets onto a $2\text{D}$ grid where colour/U-matrix shading reveals clusters invisible in raw coordinates.
- **Unsupervised clustering:** group inputs by BMU region and locate boundaries automatically via the U-matrix.
- **Topology-preserving dimensionality reduction:** map inputs to $2\text{D}$ grid coordinates $\mathbf{r}_{j^*}$ (preserving neighbourhood structure rather than linear variance as in PCA).
- **Anomaly detection:** flag inputs whose distance $\|\mathbf{x} - \mathbf{w}_{j^*}\|_2$ (quantisation error) exceeds normal thresholds.

---

## Summary

- A Self-Organising Map (SOM) extends competitive learning (**Note 08**) by updating both the winning neuron and its grid neighbours so nearby map units represent similar inputs
- Input-space Euclidean distance $\|\mathbf{x} - \mathbf{w}_j\|_2$ selects the Best Matching Unit $j^*$, while map-grid distance $d(j, j^*)$ governs neighbourhood update strength
- The Gaussian neighbourhood function $h(j, j^*) = \exp(-d(j, j^*)^2 / 2\sigma^2)$ scales the update $\Delta \mathbf{w}_j = \eta \cdot h(j, j^*) \cdot (\mathbf{x} - \mathbf{w}_j)$ smoothly across the grid
- Decaying $\eta(t)$ and $\sigma(t)$ splits training into an early **ordering phase** (global untangling) and a late **convergence phase** (fine prototype tuning)
- A trained SOM forms a $2\text{D}$ topographic map of high-dimensional data, and its **U-matrix** reveals cluster boundaries wherever adjacent grid prototypes lie far apart in input space
