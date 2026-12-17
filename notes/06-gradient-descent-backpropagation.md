# 06 — Gradient Descent & Backpropagation

---

## Part 1: The Loss Surface

**Note 05** ended with the idea that the loss function defines a surface in parameter space. This note begins there.

A neural network with $P$ parameters defines a point in a $P$-dimensional space. Every possible combination of weight values is a point in that space. The loss function assigns a scalar value — the prediction error — to every such point. Together, these form the **loss surface** (also called the **loss landscape**).

Training is the problem of finding the point in this space where the loss is minimised. The weights at that point are the weights that make the best predictions.

For a network with millions of parameters, this surface exists in millions of dimensions — impossible to visualise, but the mathematics is the same.

### Properties of the Loss Surface

Real loss surfaces are not smooth bowls. They are complex, high-dimensional landscapes with:

- **Global minimum:** the single best point — lowest loss possible.
- **Local minima:** points lower than their immediate neighbourhood, but not globally lowest.
- **Saddle points:** points where the gradient is zero, yet the surface curves upward in some directions and downward in others — not a minimum in any direction, and training can stall here.
- **Plateaus:** large flat regions where the gradient is near zero, causing training to crawl.

The loss landscape from **Note 05** illustrates this — crests are regions of high loss, troughs are regions of low loss, and the gradient descent path shows how training navigates toward the minimum.

Gradient descent navigates this surface. The direction of steepest descent at any point is given by the negative gradient.

---

## Part 2: Gradient Descent

### Derivative, Partial Derivative, and Gradient

These three terms are used throughout this note and the rest of the course. They are related but not the same thing.

**Derivative** — the rate of change of a function of a single variable:

$$\frac{dL}{dw} = \text{rate of change of } L \text{ as } w \text{ changes}$$

**Partial derivative** — the rate of change with respect to one variable while all others are held fixed:

$$\frac{\partial L}{\partial w_1} = \text{rate of change of } L \text{ as } w_1 \text{ changes, with } w_2, w_3, \ldots \text{ fixed}$$

The $\partial$ symbol (not $d$) signals that other variables exist and are being held constant.

**Gradient** — the vector that collects all partial derivatives together:

$$\nabla_W L = \begin{bmatrix} \partial L / \partial w_1 \\ \partial L / \partial w_2 \\ \vdots \\ \partial L / \partial w_n \end{bmatrix}$$

The gradient is not a new operation — it is the partial derivative applied to every parameter and assembled into a vector. It points in the direction of **steepest ascent** of the loss surface at the current weight configuration. Its negative points in the direction of steepest descent.

- **One weight:** $dL/dw$ — a scalar telling you the slope in one direction.
- **Many weights:** $\nabla_W L$ — a vector telling you the slope in every direction simultaneously.

> The gradient generalises the derivative to multiple variables. A partial derivative is one component of the gradient. Gradient descent moves in the direction of the negative gradient — the direction that decreases the loss most steeply.

---

### The Core Idea

The gradient of the loss with respect to a weight tells us how the loss changes when that weight changes:

- $\partial L / \partial w > 0$: increasing $w$ increases loss — decrease $w$
- $\partial L / \partial w < 0$: increasing $w$ decreases loss — increase $w$
- $\partial L / \partial w = 0$: loss is flat with respect to $w$ — no update needed

The update rule moves each weight in the direction that reduces the loss:

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}$$

where $\eta$ (eta) is the **learning rate** — a small positive scalar that controls the step size.

### Visualising Gradient Descent

The three panels below illustrate the effect of the learning rate. The left panel shows gradient descent with a well-chosen $\eta$ — the steps (green dots, $w_0$ through $w_5$) converge smoothly toward the minimum. The middle panel shows $\eta$ too large — the update overshoots the minimum and bounces back and forth across it. The right panel shows $\eta$ too small — after $20$ steps the parameter has barely moved from its starting position.

![Gradient descent — good convergence, η too large, η too small](images/gradient_descent.png)

### The Learning Rate

The learning rate $\eta$ is the most important hyperparameter in training. It controls how large each step is:

- **$\eta$ too large:** overshoots the minimum — loss oscillates or diverges.
- **$\eta$ too small:** converges, but extremely slowly — training stalls.
- **$\eta$ well-chosen:** converges efficiently in a reasonable number of steps.

There is no universal correct value for $\eta$. Typical starting values are in the range $0.001$ to $0.1$. Learning rate schedules (reducing $\eta$ over time) and adaptive optimisers (**Note 12**) address this problem systematically.

### For All Parameters Simultaneously

In a network with $P$ parameters, gradient descent updates every weight $w_i$ simultaneously:

$$w_i \leftarrow w_i - \eta \frac{\partial L}{\partial w_i}$$

In matrix form:

$$W \leftarrow W - \eta \nabla_W L$$

The gradient $\nabla_W L$ is a matrix of the same shape as $W$, containing the partial derivative of the loss with respect to every weight. Computing this gradient for all weights in all layers is the job of backpropagation.

---

## Part 3: Batch, Stochastic, and Mini-Batch Gradient Descent

The update rule $w \leftarrow w - \eta \, \partial L / \partial w$ requires computing the gradient. Because the gradient depends on the loss and the loss depends on the data, we must decide **which data samples** to evaluate before each update.

### Batch Gradient Descent

Use the **entire** training dataset ($n$ samples) to compute the exact gradient before each update:

```text
for each epoch:
    compute loss over ALL n training samples
    compute gradient ∂L/∂w
    update: w ← w - η * ∂L/∂w
```

- **Advantages:** Exact gradient over the full dataset; smooth, low-noise convergence.
- **Disadvantages:** Extremely slow for large datasets (only one update per full pass); requires the entire dataset in memory; can settle into sharp local minima.

### Stochastic Gradient Descent (SGD)

Use a **single** randomly chosen training sample to compute the gradient before each update:

```text
for each epoch:
    shuffle training data
    for each sample (x_i, y_i):
        compute loss on this one sample
        compute gradient ∂L/∂w
        update: w ← w - η * ∂L/∂w
```

- **Advantages:** Fast parameter updates (one update per sample); noisy updates help escape shallow local minima and saddle points; works with streaming data.
- **Disadvantages:** High-variance noisy gradients; loss oscillates rather than converging smoothly; cannot exploit GPU batch parallelism.

### Mini-Batch Gradient Descent

Use a **small batch** of $B$ samples (typically $32$–$256$) to compute each gradient update:

```text
for each epoch:
    shuffle training data
    for each mini-batch of B samples:
        compute loss over B samples
        compute gradient ∂L/∂w
        update: w ← w - η * ∂L/∂w
```

- **Advantages:** Much smoother than single-sample SGD; far faster than full-batch GD; exploits GPU matrix parallelism over $B$ samples; mild batch noise helps generalisation.
- **Disadvantages:** Introduces batch size $B$ as a hyperparameter (**Note 13**).

### Comparison

| Method | Gradient quality | Speed per update | Updates per epoch |
|---|---|---|---|
| Batch GD | Exact | Slow | $1$ |
| SGD | Noisy | Fast | $n$ (one per sample) |
| Mini-batch GD | Approximate | Moderate | $n / B$ |

In practice, **mini-batch gradient descent is the standard**. When people say "SGD" in modern deep learning, they almost always mean mini-batch SGD. The batch size $B$ is typically a power of $2$ ($32, 64, 128, 256$) to align with GPU memory architecture.

---

## Part 4: Backpropagation

### The Problem

**Note 03** identified the credit assignment problem: how do we compute $\partial L / \partial w$ for a hidden weight that has no direct connection to the output? Gradient descent requires this derivative for every weight in the network — a network with millions of weights needs millions of partial derivatives computed at every training step.

Computing each derivative independently — by perturbing each weight slightly and measuring the change in loss — would require millions of forward passes per update. This is computationally infeasible.

Backpropagation solves this by computing all gradients in a single backward pass through the network, using the **chain rule of calculus**.

### The Chain Rule

If $y = f(u)$ and $u = g(x)$, then:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

> The derivative of a composed function is the product of the derivatives of its components. A neural network is a chain of composed functions — backpropagation applies this rule systematically from output to input.

This extends to any chain of composed functions $y = f_4(f_3(f_2(f_1(x))))$:

$$\frac{dy}{dx} = \frac{dy}{df_4} \cdot \frac{df_4}{df_3} \cdot \frac{df_3}{df_2} \cdot \frac{df_2}{df_1} \cdot \frac{df_1}{dx}$$

### The General Form for a Hidden Weight

Before computing any numbers, it is worth seeing the full chain of dependencies for each weight in the 2-layer MLP (**Note 03**).

**Output layer weight** — the path from loss to $w^{(2)}_j$ passes through three nodes ($L \to \hat{y} \to z^{(2)} \to w^{(2)}_j$):

$$\frac{\partial L}{\partial w^{(2)}_j} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{d\hat{y}}{dz^{(2)}} \cdot \frac{\partial z^{(2)}}{\partial w^{(2)}_j}$$

where:

$$\frac{\partial L}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1 - y}{1 - \hat{y}}, \qquad \frac{d\hat{y}}{dz^{(2)}} = \hat{y}(1 - \hat{y}), \qquad \frac{\partial z^{(2)}}{\partial w^{(2)}_j} = h_j$$

**Hidden layer weight** — the path from loss to $w^{(1)}_{ij}$ passes through five nodes ($L \to \hat{y} \to z^{(2)} \to h_j \to z^{(1)}_j \to w^{(1)}_{ij}$):

$$\frac{\partial L}{\partial w^{(1)}_{ij}} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{d\hat{y}}{dz^{(2)}} \cdot \frac{\partial z^{(2)}}{\partial h_j} \cdot \frac{dh_j}{dz^{(1)}_j} \cdot \frac{\partial z^{(1)}_j}{\partial w^{(1)}_{ij}}$$

where the new local derivatives are:

$$\frac{\partial z^{(2)}}{\partial h_j} = w^{(2)}_j, \qquad \frac{dh_j}{dz^{(1)}_j} = h_j(1 - h_j), \qquad \frac{\partial z^{(1)}_j}{\partial w^{(1)}_{ij}} = x_i$$

Now look at the two expressions side by side. For the output layer, every weight $w^{(2)}_j$ shares the same first two factors — $\frac{\partial L}{\partial \hat{y}} \cdot \frac{d\hat{y}}{dz^{(2)}}$ — and only the last factor $h_j$ differs. For the hidden layer, every weight $w^{(1)}_{ij}$ in neuron $j$ shares the same first four factors, and only $x_i$ differs.

This shared prefix is computed once and reused for every weight in that layer. That shared quantity is **delta**:

$$\delta^{(2)} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{d\hat{y}}{dz^{(2)}} = \frac{\partial L}{\partial z^{(2)}} \qquad \text{(shared by all weights in layer 2)}$$

$$\delta^{(1)}_j = \frac{\partial L}{\partial \hat{y}} \cdot \frac{d\hat{y}}{dz^{(2)}} \cdot \frac{\partial z^{(2)}}{\partial h_j} \cdot \frac{dh_j}{dz^{(1)}_j} = \frac{\partial L}{\partial z^{(1)}_j} \qquad \text{(shared by all weights feeding neuron } j\text{)}$$

With delta defined, the weight gradients reduce to a single multiplication:

$$\frac{\partial L}{\partial w^{(2)}_j} = \delta^{(2)} \cdot h_j, \qquad \frac{\partial L}{\partial w^{(1)}_{ij}} = \delta^{(1)}_j \cdot x_i$$

> Delta is not an arbitrary definition — it is the part of the chain rule that does not change across weights in the same layer. Computing it once and reusing it is exactly what makes backpropagation efficient.

### Forward Pass and Backward Pass

Training consists of two passes. The forward pass computes predictions and stores intermediate values left to right.

![Forward Pass — compute and store intermediate values](images/forward_pass.png)

The backward pass reuses those stored values to propagate gradients right to left.

![Backward Pass — reuse stored values, two jobs per layer](images/backward_pass.png)

### Delta and the Two Jobs of Each Layer

Before tracing the backward pass, two terms need precise definitions because they are used throughout the rest of this note and the course.

- **Delta ($\delta^{(l)}$)** is the derivative of the loss with respect to the pre-activation $z^{(l)}$ of layer $l$:
  $$\delta^{(l)} = \frac{\partial L}{\partial z^{(l)}}$$
  It is not the gradient of the weights. It is an intermediate quantity — the error signal at the pre-activation of layer $l$. It lives at $z$, not at $W$ or $b$.
- **Gradient** is the derivative of the loss with respect to a learnable parameter:
  $$\frac{\partial L}{\partial W^{(l)}} \quad \text{and} \quad \frac{\partial L}{\partial b^{(l)}}$$
  Gradients are what gradient descent actually uses to update parameters. Delta is the stepping stone to get there — you cannot compute the weight gradients without first computing $\delta$.

> $\delta^{(l)} = \partial L / \partial z^{(l)}$ lives at the pre-activation. The weight gradient $\partial L / \partial W^{(l)}$ lives at the parameters. Delta is computed first and used to produce both.

Once a layer has its $\delta^{(l)}$, it performs two jobs:

**Job 1 — Update its own parameters (stays local):**

$$\frac{\partial L}{\partial W^{(l)}} = \delta^{(l)} \cdot (\text{input to layer } l)^T, \qquad \frac{\partial L}{\partial b^{(l)}} = \delta^{(l)}$$

The input to layer 2 is $h$; the input to layer 1 is $x$. These gradients are used immediately to update $W^{(l)}$ and $b^{(l)}$. They go nowhere else.

**Job 2 — Produce the backward signal for the layer below:**

$$\frac{\partial L}{\partial (\text{input to layer } l)} = (W^{(l)})^T \cdot \delta^{(l)}$$

This tells the layer below how much each of its activations contributed to the loss. The layer below then multiplies this by its own activation derivative to get its own $\delta$:

$$\delta^{(l-1)} = (W^{(l)})^T \cdot \delta^{(l)} \odot h^{(l-1)}\big(1 - h^{(l-1)}\big)$$

The boundary between layers is $\partial L / \partial h$ — the gradient with respect to the hidden activations. Delta $\delta^{(l)}$ is always local to its own layer; what crosses the boundary is $\partial L / \partial h$.

Written out for the full 2-layer network, showing both the $\delta$ shorthand and the full $\partial L / \partial z$ form:

- **Layer 2 (output):** compute delta first:
  $$\delta^{(2)} = \frac{\partial L}{\partial z^{(2)}} = \frac{\partial L}{\partial \hat{y}} \cdot \hat{y}(1 - \hat{y})$$
  - Job 1 (stays local — weight and bias gradients):
    $$\frac{\partial L}{\partial W^{(2)}} = \delta^{(2)} h^T = \frac{\partial L}{\partial z^{(2)}} h^T, \qquad \frac{\partial L}{\partial b^{(2)}} = \delta^{(2)} = \frac{\partial L}{\partial z^{(2)}}$$
  - Job 2 (crosses boundary to Layer 1 — backward signal):
    $$\frac{\partial L}{\partial h} = (W^{(2)})^T \delta^{(2)} = (W^{(2)})^T \frac{\partial L}{\partial z^{(2)}}$$
- **Layer 1 (hidden):** convert the incoming signal $\partial L / \partial h$ to delta (element-wise):
  $$\delta^{(1)} = \frac{\partial L}{\partial z^{(1)}} = \frac{\partial L}{\partial h} \odot h(1 - h)$$
  - Job 1 (stays local — weight and bias gradients):
    $$\frac{\partial L}{\partial W^{(1)}} = \delta^{(1)} x^T = \frac{\partial L}{\partial z^{(1)}} x^T, \qquad \frac{\partial L}{\partial b^{(1)}} = \delta^{(1)} = \frac{\partial L}{\partial z^{(1)}}$$
  - Job 2 (chain stops — $x$ has no parameters):
    $$\frac{\partial L}{\partial x} = (W^{(1)})^T \delta^{(1)} = (W^{(1)})^T \frac{\partial L}{\partial z^{(1)}} \qquad \text{(never used)}$$

This pattern — compute $\delta$ for a layer, use it for Job 1 and Job 2, pass $\partial L / \partial h$ to the layer below which converts it to its own $\delta$ — repeats for every layer in the network, no matter how deep.

> Backpropagation is not a separate algorithm from the chain rule — it is the chain rule applied in the right order, reusing intermediate results so that each value is computed exactly once. This is what makes it $O(P)$ rather than $O(P^2)$.

---

## Part 5: Full Worked Example — Backprop on the XOR MLP

We use the exact network from **Note 03**. This connects the forward pass you already know to the backward pass that trains it.

### Network Setup

- **Architecture:** $2$ inputs $\to$ $2$ hidden neurons $\to$ $1$ output
- **Activation:** sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$ in all layers
- **Loss function:** binary cross-entropy (BCE):

$$L = -\left[ y \log(\hat{y}) + (1 - y)\log(1 - \hat{y}) \right]$$

We use sigmoid here (not step function) because backpropagation requires a differentiable activation. BCE is the correct loss for binary classification — XOR is a binary classification problem.

### Parameters and Training Sample

With learning rate $\eta = 0.5$ and training sample $x = [0, 1]^T$, target $y = 1$ (since $0 \oplus 1 = 1$):

$$W^{(1)} = \begin{bmatrix} 1 & -1 \\ 1 & -1 \end{bmatrix}, \quad b^{(1)} = \begin{bmatrix} -0.5 \\ 1.5 \end{bmatrix}, \qquad W^{(2)} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad b^{(2)} = -1.5$$

### Step 1: Forward Pass

**Hidden layer pre-activations and activations:**

$$z^{(1)}_1 = w^{(1)}_{11} x_1 + w^{(1)}_{21} x_2 + b^{(1)}_1 = 1(0) + 1(1) + (-0.5) = 0.5$$

$$z^{(1)}_2 = w^{(1)}_{12} x_1 + w^{(1)}_{22} x_2 + b^{(1)}_2 = -1(0) + (-1)(1) + 1.5 = 0.5$$

$$h_1 = \sigma(0.5) = \frac{1}{1 + e^{-0.5}} = \frac{1}{1 + 0.6065} = 0.6225, \qquad h_2 = \sigma(0.5) = 0.6225$$

**Output layer pre-activation, prediction, and loss:**

$$z^{(2)} = w^{(2)}_{11} h_1 + w^{(2)}_{21} h_2 + b^{(2)} = 1(0.6225) + 1(0.6225) + (-1.5) = 1.2450 - 1.5 = -0.2550$$

$$\hat{y} = \sigma(-0.2550) = \frac{1}{1 + e^{0.2550}} = \frac{1}{1 + 1.2905} = 0.4366$$

*(Using $4$-decimal rounded $e^{0.255} \approx 1.2908$ gives $\hat{y} = 0.4365$.)*

$$L = -\big[1 \cdot \log(0.4365) + 0 \cdot \log(0.5635)\big] = -\log(0.4365) = 0.8297$$

### Step 2: Backward Pass

We compute gradients from output to input. For each layer we compute $\delta$ first, then use it for the weight gradients.

**Output layer delta — BCE + sigmoid simplification:**

When BCE loss is paired with a sigmoid output, the chain rule produces a clean cancellation:

$$\delta^{(2)} = \frac{\partial L}{\partial z^{(2)}} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{d\hat{y}}{dz^{(2)}} = \hat{y} - y = 0.4365 - 1 = -0.5635$$

> BCE paired with sigmoid output always gives $\delta^{(2)} = \hat{y} - y$ — the output delta is simply the prediction error.

**Output layer weight and bias gradients:**

$$\frac{\partial L}{\partial w^{(2)}_{11}} = \delta^{(2)} h_1 = -0.5635 \times 0.6225 = -0.3508$$

$$\frac{\partial L}{\partial w^{(2)}_{21}} = \delta^{(2)} h_2 = -0.5635 \times 0.6225 = -0.3508, \qquad \frac{\partial L}{\partial b^{(2)}} = \delta^{(2)} = -0.5635$$

**Backward signal to hidden layer:**

$$\frac{\partial L}{\partial h_1} = \delta^{(2)} w^{(2)}_{11} = -0.5635 \times 1 = -0.5635, \qquad \frac{\partial L}{\partial h_2} = \delta^{(2)} w^{(2)}_{21} = -0.5635 \times 1 = -0.5635$$

**Hidden layer delta:**

$$\delta^{(1)}_1 = \frac{\partial L}{\partial h_1} \cdot h_1(1 - h_1) = -0.5635 \times (0.6225 \times 0.3775) = -0.5635 \times 0.2350 = -0.1324$$

$$\delta^{(1)}_2 = \frac{\partial L}{\partial h_2} \cdot h_2(1 - h_2) = -0.5635 \times 0.2350 = -0.1324$$

**Hidden layer weight and bias gradients:**

$$\frac{\partial L}{\partial w^{(1)}_{11}} = \delta^{(1)}_1 x_1 = -0.1324 \times 0 = 0, \qquad \frac{\partial L}{\partial w^{(1)}_{21}} = \delta^{(1)}_1 x_2 = -0.1324 \times 1 = -0.1324, \qquad \frac{\partial L}{\partial b^{(1)}_1} = -0.1324$$

$$\frac{\partial L}{\partial w^{(1)}_{12}} = \delta^{(1)}_2 x_1 = -0.1324 \times 0 = 0, \qquad \frac{\partial L}{\partial w^{(1)}_{22}} = \delta^{(1)}_2 x_2 = -0.1324 \times 1 = -0.1324, \qquad \frac{\partial L}{\partial b^{(1)}_2} = -0.1324$$

### Step 3: Weight Update

Applying $w \leftarrow w - \eta \, \partial L / \partial w$ with $\eta = 0.5$:

**Output layer:**

$$w^{(2)}_{11} \leftarrow 1 - 0.5(-0.3508) = 1.1754, \qquad w^{(2)}_{21} \leftarrow 1 - 0.5(-0.3508) = 1.1754$$

$$b^{(2)} \leftarrow -1.5 - 0.5(-0.5635) = -1.2182$$

**Hidden layer:**

$$w^{(1)}_{11} \leftarrow 1 - 0.5(0) = 1.0, \qquad w^{(1)}_{21} \leftarrow 1 - 0.5(-0.1324) = 1.0662, \qquad b^{(1)}_1 \leftarrow -0.5 - 0.5(-0.1324) = -0.4338$$

$$w^{(1)}_{12} \leftarrow -1 - 0.5(0) = -1.0, \qquad w^{(1)}_{22} \leftarrow -1 - 0.5(-0.1324) = -0.9338, \qquad b^{(1)}_2 \leftarrow 1.5 - 0.5(-0.1324) = 1.5662$$

After this single update, the network's prediction on $x = [0, 1]^T$ moves closer to $y = 1$. Training repeats this process over all samples, for many epochs, until the loss converges.

### What the Worked Example Shows

1. The forward pass computes predictions and stores intermediate values ($h_1, h_2, \hat{y}$) needed for derivatives
2. The backward pass propagates the error signal from output to input
3. BCE + sigmoid output gives $\delta^{(2)} = \hat{y} - y$ — the simplest possible output delta
4. Each weight's gradient measures its contribution to the final error
5. Weights connected to inputs that were zero ($x_1 = 0$) receive zero gradient — they cannot be updated from this sample
6. The chain rule links every weight to the final loss through the computation graph

---

## Part 6: Vanishing and Exploding Gradients

### Vanishing Gradients

Backpropagation multiplies gradients layer by layer. If each layer contributes a factor smaller than $1$ to the gradient, the signal shrinks exponentially as it travels backward:

$$\text{Gradient at layer } l \approx \delta_{\text{output}} \times \prod_{k=l}^{L} \frac{d\sigma}{dz_k}$$

For sigmoid, $d\sigma / dz \le 0.25$. For a $10$-layer sigmoid network:

$$\text{Gradient at layer } 1 \approx \delta_{\text{output}} \times 0.25^{10} \approx \delta_{\text{output}} \times 10^{-6}$$

The gradient has shrunk by a factor of a million. Early layers receive almost no signal and their weights barely move — the network effectively only trains its last few layers.

**Why ReLU helps:** For $z > 0$, ReLU has derivative exactly $1$. The gradient passes through unchanged without exponential shrinkage:

$$\text{Gradient at layer } 1 \approx \delta_{\text{output}} \times 1^{10} = \delta_{\text{output}}$$

No shrinkage — this is the primary reason ReLU enabled deep networks.

> Vanishing gradients are not a training slowdown — they are a training failure. Early layers stop learning entirely. ReLU solves this by passing gradients through unchanged for positive activations.

**Residual connections** (used in ResNets, **Note 21**) provide an additional mechanism — they create direct gradient paths that bypass layers entirely, further alleviating vanishing gradients in very deep networks.

### Exploding Gradients

The opposite problem: if each layer contributes a factor greater than $1$, gradients grow exponentially (for example, across $10$ layers with factor $2$, $\text{Gradient at layer } 1 \approx \delta_{\text{output}} \times 2^{10} = 1024 \times \delta_{\text{output}}$).

Weight updates become enormous. The network diverges — loss increases instead of decreasing, and weights become `NaN`.

Exploding gradients are most common in:

- **Recurrent networks** (**Note 24**): gradients flow through many time steps
- **Poorly initialised networks:** large initial weights amplify gradients

**Gradient clipping** is the standard fix — if the gradient norm exceeds a threshold $\tau$, rescale it:

$$\text{if } \|\nabla L\|_2 > \tau: \qquad \nabla L \leftarrow \nabla L \times \frac{\tau}{\|\nabla L\|_2}$$

This caps the magnitude of the update without changing its direction. For example, without clipping, $\nabla L = [500, 300, 800]^T$ produces an enormous diverging update; with clipping ($\tau = 1$), $\|\nabla L\|_2 = \sqrt{500^2 + 300^2 + 800^2} \approx 990$, so $\nabla L \leftarrow \nabla L / 990 \approx [0.505, 0.303, 0.808]^T$ — giving a controlled update in the same direction.

> Gradient clipping does not fix the underlying cause of exploding gradients — it prevents the damage. Better weight initialisation (**Note 10**) and architecture choices address the root cause.

---

## Summary

- The loss surface is the landscape defined by the loss function over all possible weight values — training is the problem of finding the minimum
- A partial derivative $\partial L / \partial w$ measures how the loss changes with respect to one weight; the gradient $\nabla_W L$ is the vector of all partial derivatives and points in the direction of steepest ascent
- Gradient descent updates each weight in the direction that reduces the loss: $w \leftarrow w - \eta \frac{\partial L}{\partial w}$
- The learning rate $\eta$ controls step size — too large overshoots, too small converges slowly; adaptive optimisers (**Note 12**) address this systematically
- Batch GD uses all $n$ samples per update (exact but slow), SGD uses one sample (fast but noisy), and mini-batch GD uses $B$ samples (the standard in practice)
- Backpropagation computes all gradients in a single backward pass using the chain rule — computing and reusing pre-activation deltas $\delta^{(l)} = \partial L / \partial z^{(l)}$ makes training deep networks $O(P)$ instead of $O(P^2)$
- The forward pass computes predictions and stores intermediate values; the backward pass reuses those values to compute parameter gradients locally and pass $\partial L / \partial h$ from output to input
- Vanishing gradients occur when gradient factors less than $1$ multiply across many layers — sigmoid causes this, while ReLU and residual connections (**Note 21**) largely solve it
- Exploding gradients occur when gradient factors greater than $1$ multiply across many layers — gradient clipping caps $\|\nabla L\|_2$ while keeping the update direction unchanged
