# 06 — Gradient Descent & Backpropagation

---

## Part 1: The Loss Surface

**Note 05** ended with the idea that the loss function defines a surface in parameter space. This note begins there.

A neural network with P parameters defines a point in a P-dimensional space. Every possible combination of weight values is a point in that space. The loss function assigns a scalar value — the prediction error — to every such point. Together, these form the **loss surface** (also called the **loss landscape**).

Training is the problem of finding the point in this space where the loss is minimised. The weights at that point are the weights that make the best predictions.

For a network with millions of parameters, this surface exists in millions of dimensions — impossible to visualise, but the mathematics is the same.

### Properties of the Loss Surface

Real loss surfaces are not smooth bowls. They are complex, high-dimensional landscapes with:

```
Global minimum:   the single best point — lowest loss possible
Local minima:     points lower than their immediate neighbourhood, but not globally lowest
Saddle points:    gradient is zero, but the surface curves up in some directions and down
                  in others — not a minimum in any direction, training can stall here
Plateaus:         large flat regions where gradient is near zero — training stalls
```

The loss landscape from **Note 05** illustrates this — crests are regions of high loss, troughs are regions of low loss, and the gradient descent path shows how training navigates toward the minimum.

Gradient descent navigates this surface. The direction of steepest descent at any point is given by the negative gradient.

---

## Part 2: Gradient Descent

### Derivative, Partial Derivative, and Gradient

These three terms are used throughout this note and the rest of the course. They are related but not the same thing.

**Derivative** — the rate of change of a function of a single variable:

$$
\frac{dL}{dw} = \text{rate of change of } L \text{ as } w \text{ changes}
$$

**Partial derivative** — the rate of change with respect to one variable while all others are held fixed:

$$
\frac{\partial L}{\partial w_1} = \text{rate of change of } L \text{ as } w_1 \text{ changes, with } w_2, w_3, \ldots \text{ fixed}
$$

The ∂ symbol (not d) signals that other variables exist and are being held constant.

**Gradient** — the vector that collects all partial derivatives together:

$$
\nabla_W L = \begin{bmatrix} \partial L / \partial w_1 \\ \partial L / \partial w_2 \\ \vdots \\ \partial L / \partial w_n \end{bmatrix}
$$

The gradient is not a new operation — it is the partial derivative applied to every parameter and assembled into a vector. It points in the direction of **steepest ascent** of the loss surface at the current weight configuration. Its negative points in the direction of steepest descent.

```
One weight:    dL/dw    — a scalar, tells you the slope in one direction
Many weights:  ∇_W L   — a vector, tells you the slope in every direction simultaneously
```

> The gradient generalises the derivative to multiple variables. A partial derivative is one component of the gradient. Gradient descent moves in the direction of the negative gradient — the direction that decreases the loss most steeply.

---

### The Core Idea

The gradient of the loss with respect to a weight tells us how the loss changes when that weight changes:

- $\partial L / \partial w > 0$: increasing $w$ increases loss — decrease $w$
- $\partial L / \partial w < 0$: increasing $w$ decreases loss — increase $w$
- $\partial L / \partial w = 0$: loss is flat with respect to $w$ — no update needed

The update rule moves each weight in the direction that reduces the loss:

$$
w \leftarrow w - \eta \times \frac{\partial L}{\partial w}
$$

Where η (eta) is the **learning rate** — a small positive scalar that controls the step size.

### Visualising Gradient Descent

The three panels below illustrate the effect of the learning rate. The left panel shows gradient descent with a well-chosen η — the steps (green dots, w0 through w5) converge smoothly toward the minimum. The middle panel shows η too large — the update overshoots the minimum and bounces back and forth across it. The right panel shows η too small — after 20 steps the parameter has barely moved from its starting position.

![Gradient descent — good convergence, η too large, η too small](images/gradient_descent.png)

### The Learning Rate

The learning rate η is the most important hyperparameter in training. It controls how large each step is.

```
η too large:   overshoots the minimum — loss oscillates or diverges
η too small:   converges, but extremely slowly — training stalls
η just right:  converges efficiently in a reasonable number of steps
```

There is no universal correct value for η. Typical starting values are in the range 0.001 to 0.1. Learning rate schedules (reducing η over time) and adaptive optimisers (**Note 12**) address this problem more systematically.

### For All Parameters Simultaneously

In a network with $P$ parameters, gradient descent updates all weights simultaneously:

```
For each weight wᵢ:
  wᵢ ← wᵢ − η × ∂L/∂wᵢ
```

In matrix form:

$$
W \leftarrow W - \eta \times \nabla_W L
$$

The gradient ∇_W L is a matrix of the same shape as W, containing the partial derivative of the loss with respect to every weight. Computing this gradient for all weights in all layers is the job of backpropagation.

---

## Part 3: Batch, Stochastic, and Mini-Batch Gradient Descent

The update rule `w ← w − η × ∂L/∂w` requires computing the gradient. But the gradient depends on the loss, and the loss depends on the data. The question is: which data do we use to compute each gradient update?

### Batch Gradient Descent

Use the entire training dataset to compute the gradient before each update.

```
For each epoch:
  Compute loss over ALL n training samples
  Compute gradient ∂L/∂w
  Update: w ← w − η × ∂L/∂w
```

```
Advantages:
  ✓ Gradient is exact — computed over the full dataset
  ✓ Stable convergence — no noise in the update direction

Disadvantages:
  ✗ Extremely slow for large datasets — one update per full pass
  ✗ Requires entire dataset in memory
  ✗ Can get stuck in sharp local minima
```

### Stochastic Gradient Descent (SGD)

Use a single randomly chosen training sample to compute the gradient before each update.

```
For each epoch:
  Shuffle training data
  For each sample (xᵢ, yᵢ):
    Compute loss on this one sample
    Compute gradient ∂L/∂w
    Update: w ← w − η × ∂L/∂w
```

```
Advantages:
  ✓ Very fast — one update per sample
  ✓ Noisy updates can escape local minima and saddle points
  ✓ Works with streaming data

Disadvantages:
  ✗ Gradient is noisy — single sample is not representative of full dataset
  ✗ Loss oscillates — does not converge smoothly
  ✗ Cannot exploit GPU parallelism efficiently
```

### Mini-Batch Gradient Descent

Use a small batch of B samples (typically 32–256) to compute each gradient update.

```
For each epoch:
  Shuffle training data
  For each mini-batch of B samples:
    Compute loss over B samples
    Compute gradient ∂L/∂w
    Update: w ← w − η × ∂L/∂w
```

```
Advantages:
  ✓ More stable than SGD — gradient averaged over B samples
  ✓ Faster than batch GD — many updates per epoch
  ✓ Exploits GPU parallelism — matrix operations over B samples
  ✓ Noise helps escape local minima

Disadvantages:
  ✗ Batch size B is another hyperparameter to tune
```

### Comparison

| Method | Gradient quality | Speed per update | Updates per epoch |
|---|---|---|---|
| Batch GD | Exact | Slow | 1 |
| SGD | Noisy | Fast | n (one per sample) |
| Mini-batch GD | Approximate | Moderate | n/B |

In practice, **mini-batch gradient descent is the standard**. When people say "SGD" in modern deep learning, they almost always mean mini-batch SGD. The batch size B is typically a power of 2 (32, 64, 128, 256) to align with GPU memory architecture.

---

## Part 4: Backpropagation

### The Problem

**Note 03** identified the credit assignment problem: how do we compute ∂L/∂w for a hidden weight that has no direct connection to the output? Gradient descent requires this derivative for every weight in the network — a network with millions of weights needs millions of partial derivatives computed at every training step.

Computing each derivative independently — by perturbing each weight slightly and measuring the change in loss — would require millions of forward passes per update. This is computationally infeasible.

Backpropagation solves this by computing all gradients in a single backward pass through the network, using the **chain rule of calculus**.

### The Chain Rule

If y = f(u) and u = g(x), then:

$$
\frac{dy}{dx} = \frac{dy}{du} \times \frac{du}{dx}
$$

> The derivative of a composed function is the product of the derivatives of its components. A neural network is exactly a chain of composed functions — backpropagation applies this rule systematically from output to input.

This extends to any chain of composed functions:

$$
y = f_4(f_3(f_2(f_1(x))))
$$

$$
\frac{dy}{dx} = \frac{dy}{df_4} \times \frac{df_4}{df_3} \times \frac{df_3}{df_2} \times \frac{df_2}{df_1} \times \frac{df_1}{dx}
$$

### The General Form for a Hidden Weight

Before computing any numbers, it is worth seeing the full chain of dependencies for each weight in the 2-layer MLP.

**Output layer weight** — the path from loss to w⁽²⁾ⱼ passes through three nodes:

$$
L \rightarrow \hat{y} \rightarrow z^{(2)} \rightarrow w^{(2)}_j
$$

$$
\frac{\partial L}{\partial w^{(2)}_j} = \frac{\partial L}{\partial \hat{y}} \times \frac{d\hat{y}}{dz^{(2)}} \times \frac{\partial z^{(2)}}{\partial w^{(2)}_j}
$$

$$
\frac{\partial L}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}} \qquad \text{(from the loss function)}
$$
$$
\frac{d\hat{y}}{dz^{(2)}} = \hat{y}(1-\hat{y}) \qquad \text{(output activation derivative)}
$$
$$
\frac{\partial z^{(2)}}{\partial w^{(2)}_j} = h_j \qquad \text{(the hidden activation that fed this weight)}
$$

**Hidden layer weight** — the path from loss to w⁽¹⁾ᵢⱼ passes through five nodes:

$$
L \rightarrow \hat{y} \rightarrow z^{(2)} \rightarrow h_j \rightarrow z^{(1)}_j \rightarrow w^{(1)}_{ij}
$$

$$
\frac{\partial L}{\partial w^{(1)}_{ij}} = \frac{\partial L}{\partial \hat{y}} \times \frac{d\hat{y}}{dz^{(2)}} \times \frac{\partial z^{(2)}}{\partial h_j} \times \frac{dh_j}{dz^{(1)}_j} \times \frac{\partial z^{(1)}_j}{\partial w^{(1)}_{ij}}
$$

$$
\frac{\partial L}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}} \qquad \text{(from the loss function)}
$$
$$
\frac{d\hat{y}}{dz^{(2)}} = \hat{y}(1-\hat{y}) \qquad \text{(output activation derivative)}
$$
$$
\frac{\partial z^{(2)}}{\partial h_j} = w^{(2)}_j \qquad \text{(output layer weight)}
$$
$$
\frac{dh_j}{dz^{(1)}_j} = h_j(1-h_j) \qquad \text{(hidden activation derivative)}
$$
$$
\frac{\partial z^{(1)}_j}{\partial w^{(1)}_{ij}} = x_i \qquad \text{(the input that fed this weight)}
$$

Now look at the two expressions side by side. For the output layer, every weight w⁽²⁾ⱼ shares the same first two factors — `∂L/∂ŷ × dŷ/dz⁽²⁾` — and only the last factor hⱼ differs. For the hidden layer, every weight w⁽¹⁾ᵢⱼ in neuron j shares the same first four factors, and only the last factor xᵢ differs.

This shared prefix is computed once and reused for every weight in that layer. That shared quantity is **delta**:

$$
\delta^{(2)} = \frac{\partial L}{\partial \hat{y}} \times \frac{d\hat{y}}{dz^{(2)}} = \frac{\partial L}{\partial z^{(2)}} \qquad \text{(same for all weights in layer 2)}
$$

$$
\delta^{(1)}_j = \frac{\partial L}{\partial \hat{y}} \times \frac{d\hat{y}}{dz^{(2)}} \times \frac{\partial z^{(2)}}{\partial h_j} \times \frac{dh_j}{dz^{(1)}_j} = \frac{\partial L}{\partial z^{(1)}_j} \qquad \text{(same for all weights feeding neuron } j \text{)}
$$

With delta defined, the weight gradients reduce to a single multiplication:

$$
\frac{\partial L}{\partial w^{(2)}_j} = \delta^{(2)} \times h_j
$$

$$
\frac{\partial L}{\partial w^{(1)}_{ij}} = \delta^{(1)}_j \times x_i
$$

> Delta is not an arbitrary definition — it is the part of the chain rule that does not change across weights in the same layer. Computing it once and reusing it is exactly what makes backpropagation efficient.

### Forward Pass and Backward Pass

Training consists of two passes. The forward pass computes predictions and stores intermediate values left to right.

![Forward Pass — compute and store intermediate values](images/forward_pass.png)

The backward pass reuses those stored values to propagate gradients right to left.

![Backward Pass — reuse stored values, two jobs per layer](images/backward_pass.png)

### Delta and the Two Jobs of Each Layer

Before tracing the backward pass, two terms need precise definitions because they are used throughout the rest of this note and the course.

**Delta (δ⁽ˡ⁾)** is the derivative of the loss with respect to the pre-activation z⁽ˡ⁾ of layer l:

$$
\delta^{(l)} = \frac{\partial L}{\partial z^{(l)}}
$$

It is not the gradient of the weights. It is an intermediate quantity — the error signal at the pre-activation of layer l. It lives at z, not at W or b.

**Gradient** is the derivative of the loss with respect to a learnable parameter:

$$
\frac{\partial L}{\partial W^{(l)}} \quad \text{and} \quad \frac{\partial L}{\partial b^{(l)}}
$$

Gradients are what gradient descent actually uses to update parameters. Delta is the stepping stone to get there — you cannot compute the weight gradients without first computing δ.

> δ⁽ˡ⁾ = ∂L/∂z⁽ˡ⁾ lives at the pre-activation. The weight gradient ∂L/∂W⁽ˡ⁾ lives at the parameters. Delta is computed first and used to produce both.

Once a layer has its δ, it does exactly two jobs:

**Job 1 — Update its own parameters (stays local):**

$$
\frac{\partial L}{\partial W^{(l)}} = \delta^{(l)} \cdot (\text{input to layer } l)^T
$$

$$
\frac{\partial L}{\partial b^{(l)}} = \delta^{(l)}
$$

The input to layer 2 is h; the input to layer 1 is x. These gradients are used immediately to update W⁽ˡ⁾ and b⁽ˡ⁾. They go nowhere else.

**Job 2 — Produce the backward signal for the layer below:**

$$
\frac{\partial L}{\partial (\text{input to layer } l)} = (W^{(l)})^T \cdot \delta^{(l)}
$$

This tells the layer below how much each of its activations contributed to the loss. The layer below then multiplies this by its own activation derivative to get its own δ:

$$
\delta^{(l-1)} = (W^{(l)})^T \cdot \delta^{(l)} \times h^{(l-1)}(1 - h^{(l-1)})
$$

The boundary between layers is ∂L/∂h — the gradient with respect to the hidden activations. Delta δ⁽ˡ⁾ is always local to its own layer; what crosses the boundary is ∂L/∂h.

Written out for the full 2-layer network, showing both the δ shorthand and the full ∂L/∂z form:

```
── Layer 2 ───────────────────────────────────────────────────────────────────

δ⁽²⁾  =  ∂L/∂z⁽²⁾  =  ∂L/∂ŷ × ŷ(1−ŷ)              ← compute delta first

Job 1 (stays local):
  ∂L/∂W⁽²⁾  =  δ⁽²⁾ · hᵀ        =  ∂L/∂z⁽²⁾ · hᵀ        ← weight gradient
  ∂L/∂b⁽²⁾  =  δ⁽²⁾             =  ∂L/∂z⁽²⁾              ← bias gradient

Job 2 (crosses boundary to Layer 1):
  ∂L/∂h     =  (W⁽²⁾)ᵀ · δ⁽²⁾  =  (W⁽²⁾)ᵀ · ∂L/∂z⁽²⁾   ← backward signal

── Layer 1 ───────────────────────────────────────────────────────────────────

δ⁽¹⁾  =  ∂L/∂z⁽¹⁾  =  ∂L/∂h × h(1−h)   (element-wise)   ← convert incoming signal to delta

Job 1 (stays local):
  ∂L/∂W⁽¹⁾  =  δ⁽¹⁾ · xᵀ        =  ∂L/∂z⁽¹⁾ · xᵀ        ← weight gradient
  ∂L/∂b⁽¹⁾  =  δ⁽¹⁾             =  ∂L/∂z⁽¹⁾              ← bias gradient

Job 2 (chain stops — x has no parameters):
  ∂L/∂x     =  (W⁽¹⁾)ᵀ · δ⁽¹⁾  =  (W⁽¹⁾)ᵀ · ∂L/∂z⁽¹⁾   ← never used
```

This pattern — compute δ for a layer, use it for Job 1 and Job 2, pass ∂L/∂h to the layer below which converts it to its own δ — repeats for every layer in the network, no matter how deep.

> Backpropagation is not a separate algorithm from the chain rule — it is the chain rule applied in the right order, reusing intermediate results so that each value is computed exactly once. This is what makes it O(P) rather than O(P²).

---

## Part 5: Full Worked Example — Backprop on the XOR MLP

We use the exact network from **Note 03**. This connects the forward pass you already know to the backward pass that trains it.

### Network Setup

```
Architecture: 2 inputs → 2 hidden neurons → 1 output
Activation: sigmoid σ(z) = 1/(1+e⁻ᶻ) in all layers
```

$$
L = -\left[ y \cdot \log(\hat{y}) + (1-y) \cdot \log(1-\hat{y}) \right]
$$

We use sigmoid here (not step function) because backpropagation requires a differentiable activation. BCE is the correct loss for binary classification — XOR is a binary classification problem.

### Parameters (initialised for this example)

```
W⁽¹⁾ = ⎡1   -1⎤    b⁽¹⁾ = ⎡-0.5⎤
       ⎣1   -1⎦           ⎣ 1.5⎦

W⁽²⁾ = ⎡1⎤    b⁽²⁾ = -1.5
       ⎣1⎦

Learning rate η = 0.5
```

### Training Sample

```
x = [0, 1],   y = 1   (XOR: 0 XOR 1 = 1)
```

---

### Step 1: Forward Pass

**Hidden layer pre-activations:**

```
z₁⁽¹⁾ = w⁽¹⁾₁₁·x₁ + w⁽¹⁾₂₁·x₂ + b₁⁽¹⁾
       = 1(0) + 1(1) + (−0.5)
       = 0.5

z₂⁽¹⁾ = w⁽¹⁾₁₂·x₁ + w⁽¹⁾₂₂·x₂ + b₂⁽¹⁾
       = −1(0) + (−1)(1) + 1.5
       = 0.5
```

**Hidden layer activations:**

```
h₁ = σ(0.5) = 1/(1 + e⁻⁰·⁵) = 1/(1 + 0.6065) = 0.6225
h₂ = σ(0.5) = 0.6225
```

**Output layer pre-activation:**

```
z⁽²⁾ = w⁽²⁾₁₁·h₁ + w⁽²⁾₂₁·h₂ + b⁽²⁾
      = 1(0.6225) + 1(0.6225) + (−1.5)
      = 1.245 − 1.5
      = −0.255
```

**Output:**

```
ŷ = σ(−0.255) = 1/(1 + e⁰·²⁵⁵) = 1/(1 + 1.2908) = 0.4365
```

**Loss:**

```
L = −[y·log(ŷ) + (1−y)·log(1−ŷ)]
  = −[1·log(0.4365) + 0·log(0.5635)]
  = −log(0.4365)
  = 0.8297
```

---

### Step 2: Backward Pass

We compute gradients from output to input. For each layer we compute δ first, then use it for the weight gradients.

**Output layer delta — BCE + sigmoid simplification:**

When BCE loss is paired with a sigmoid output, the chain rule produces a clean cancellation:

$$
\delta^{(2)} = \frac{\partial L}{\partial z^{(2)}} = \frac{\partial L}{\partial \hat{y}} \times \frac{d\hat{y}}{dz^{(2)}} = \hat{y} - y = 0.4365 - 1 = -0.5635
$$

> BCE paired with sigmoid output always gives δ⁽²⁾ = ŷ − y. The sigmoid derivative cancels with the BCE denominator — the output delta is simply the prediction error.

**Output layer weight gradients:**

```
∂L/∂w⁽²⁾₁₁ = δ⁽²⁾ × h₁ = −0.5635 × 0.6225 = −0.3508
∂L/∂w⁽²⁾₂₁ = δ⁽²⁾ × h₂ = −0.5635 × 0.6225 = −0.3508
∂L/∂b⁽²⁾   = δ⁽²⁾ × 1  = −0.5635
```

**Propagate backward signal to hidden layer:**

```
∂L/∂h₁ = δ⁽²⁾ × w⁽²⁾₁₁ = −0.5635 × 1 = −0.5635
∂L/∂h₂ = δ⁽²⁾ × w⁽²⁾₂₁ = −0.5635 × 1 = −0.5635
```

**Hidden layer delta:**

```
δ⁽¹⁾₁ = ∂L/∂z₁⁽¹⁾ = ∂L/∂h₁ × dh₁/dz₁⁽¹⁾
       = ∂L/∂h₁ × h₁(1−h₁)
       = −0.5635 × 0.6225 × 0.3775
       = −0.5635 × 0.2350
       = −0.1324

δ⁽¹⁾₂ = ∂L/∂z₂⁽¹⁾ = ∂L/∂h₂ × dh₂/dz₂⁽¹⁾
       = −0.5635 × 0.2350
       = −0.1324
```

**Hidden layer weight gradients:**

```
∂L/∂w⁽¹⁾₁₁ = δ⁽¹⁾₁ × x₁ = −0.1324 × 0 = 0
∂L/∂w⁽¹⁾₂₁ = δ⁽¹⁾₁ × x₂ = −0.1324 × 1 = −0.1324
∂L/∂b₁⁽¹⁾  = δ⁽¹⁾₁ × 1  = −0.1324

∂L/∂w⁽¹⁾₁₂ = δ⁽¹⁾₂ × x₁ = −0.1324 × 0 = 0
∂L/∂w⁽¹⁾₂₂ = δ⁽¹⁾₂ × x₂ = −0.1324 × 1 = −0.1324
∂L/∂b₂⁽¹⁾  = δ⁽¹⁾₂ × 1  = −0.1324
```

---

### Step 3: Weight Update

Apply gradient descent with η = 0.5:

$$
w \leftarrow w - \eta \times \frac{\partial L}{\partial w}
$$

**Output layer:**

```
w⁽²⁾₁₁ ← 1 − 0.5 × (−0.3508) = 1 + 0.1754 = 1.1754
w⁽²⁾₂₁ ← 1 − 0.5 × (−0.3508) = 1.1754
b⁽²⁾   ← −1.5 − 0.5 × (−0.5635) = −1.5 + 0.2818 = −1.2182
```

**Hidden layer:**

```
w⁽¹⁾₁₁ ← 1 − 0.5 × 0 = 1.0
w⁽¹⁾₂₁ ← 1 − 0.5 × (−0.1324) = 1 + 0.0662 = 1.0662
b₁⁽¹⁾  ← −0.5 − 0.5 × (−0.1324) = −0.5 + 0.0662 = −0.4338

w⁽¹⁾₁₂ ← −1 − 0.5 × 0 = −1.0
w⁽¹⁾₂₂ ← −1 − 0.5 × (−0.1324) = −1 + 0.0662 = −0.9338
b₂⁽¹⁾  ← 1.5 − 0.5 × (−0.1324) = 1.5 + 0.0662 = 1.5662
```

After this single update, the network's prediction on x = [0,1] would be slightly closer to y = 1. Training repeats this process over all samples, for many epochs, until the loss converges.

### What the Worked Example Shows

```
1. The forward pass computes predictions and stores intermediate values
2. The backward pass propagates the error signal from output to input
3. BCE + sigmoid output gives δ⁽²⁾ = ŷ − y — the simplest possible output delta
4. Each weight's gradient measures its contribution to the final error
5. Weights connected to inputs that were zero (x₁ = 0) receive zero gradient
   — they cannot be updated from this sample
6. The chain rule links every weight to the final loss through the computation graph
```

---

## Part 6: Vanishing and Exploding Gradients

### Vanishing Gradients

Backpropagation multiplies gradients layer by layer. If each layer contributes a factor less than 1 to the gradient, the signal shrinks exponentially as it travels backward.

$$
\text{Gradient at layer } l = \delta_{\text{output}} \times \prod_{k=l}^{L} \frac{d\sigma}{dz_k}
$$

For sigmoid: $d\sigma/dz \leq 0.25$. For a 10-layer sigmoid network:

$$
\text{Gradient at layer 1} \approx \delta_{\text{output}} \times 0.25^{10} \approx \delta_{\text{output}} \times 10^{-6}
$$

The gradient has shrunk by a factor of a million. Early layers receive almost no signal and their weights barely move. The network effectively only trains its last few layers.

**Why ReLU helps:**

For z > 0, ReLU has derivative exactly 1. The gradient passes through unchanged:

```
Gradient at layer 1 ≈ δ_output × 1¹⁰ = δ_output
```

No shrinkage. This is the primary reason ReLU enabled deep networks.

> Vanishing gradients are not a training slowdown — they are a training failure. Early layers stop learning entirely. ReLU solves this by passing gradients through unchanged for positive activations.

**Residual connections** (used in ResNets, covered in later notes) provide an additional mechanism — they create direct gradient paths that bypass layers entirely, further alleviating vanishing gradients in very deep networks.

### Exploding Gradients

The opposite problem: if each layer contributes a factor greater than 1, gradients grow exponentially.

```
Gradient at layer 1 ≈ δ_output × 2¹⁰ = 1024 × δ_output
```

Weight updates become enormous. The network diverges — loss increases instead of decreasing, weights become NaN.

Exploding gradients are most common in:
- Recurrent networks (**Note 24**) — gradients flow through many time steps
- Poorly initialised networks — large initial weights amplify gradients

**Gradient clipping** is the standard fix: if the gradient norm exceeds a threshold, rescale it:

$$
\text{if } \|\nabla L\| > \text{threshold}: \quad \nabla L \leftarrow \nabla L \times \frac{\text{threshold}}{\|\nabla L\|}
$$

This caps the magnitude of the update without changing its direction.

```
Without clipping:   gradient = [500, 300, 800]   → enormous update, diverges
With clipping (threshold=1):
  norm = √(500² + 300² + 800²) ≈ 990
  gradient ← gradient × (1/990) ≈ [0.505, 0.303, 0.808]   → controlled update
```

> Gradient clipping does not fix the underlying cause of exploding gradients — it prevents the damage. Better weight initialisation (**Note 10**) and architecture choices address the root cause.

---

## Summary

Key takeaways:

- The loss surface is the landscape defined by the loss function over all possible weight values — training is the problem of finding the minimum
- A partial derivative ∂L/∂w measures how the loss changes with respect to one weight; the gradient ∇_W L is the vector of all partial derivatives — it points in the direction of steepest ascent
- Gradient descent updates each weight in the direction that reduces the loss: $w \leftarrow w - \eta \times \partial L / \partial w$
- The learning rate η controls step size — too large overshoots, too small converges slowly; adaptive optimisers (**Note 12**) address this systematically
- Batch GD uses all data per update (exact but slow), SGD uses one sample (fast but noisy), mini-batch GD uses B samples (the standard in practice)
- Backpropagation computes all gradients in a single backward pass using the chain rule — it is the algorithm that makes training deep networks computationally feasible
- The forward pass computes predictions and stores intermediate values; the backward pass uses those values to propagate the error signal from output to input
- Vanishing gradients occur when gradient factors less than 1 multiply across many layers — sigmoid causes this, ReLU largely solves it
- Exploding gradients occur when gradient factors greater than 1 multiply across many layers — gradient clipping is the standard fix
