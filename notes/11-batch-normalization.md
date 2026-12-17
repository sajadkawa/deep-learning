# 11 — Batch Normalization

---

## Part 1: The Problem Batch Normalization Solves

Training a deep network is an optimisation problem over many layers simultaneously. Every weight update in one layer changes the distribution of inputs to the next layer. The layer above then receives a shifted distribution and must adapt — while simultaneously shifting the distribution seen by the layer above it. This happens at every layer and every gradient step throughout training.

This phenomenon is called **internal covariate shift**: the distribution of each layer's inputs changes continuously during training because the parameters of all preceding layers are changing.

The consequence is that each layer spends part of its capacity chasing a moving target rather than learning the task. This slows convergence, forces conservative learning rates, and makes deep networks highly sensitive to weight initialisation (**Note 10**).

> Internal covariate shift does not prevent learning — it makes learning slower and less stable. Each layer must continuously re-adapt to the shifting output of the layer below it, rather than learning from a stable input distribution.

The two rows below show activation distributions at each layer during a forward pass — without batch norm (top) the distributions drift and spread across layers, whereas with batch norm (bottom) they remain consistent.

![Internal covariate shift — activation distributions across layers with and without batch norm](images/covariate_shift.png)

Batch normalization addresses this directly: it standardises the inputs to each layer over every mini-batch, so every layer always sees a consistent mean and variance regardless of how upstream weights change.

---

## Part 2: Batch Normalization Forward Pass

Batch normalization operates on a mini-batch of activations. For a given feature and a mini-batch of $m$ examples, it applies four steps to the pre-activations $z^{(l)} = \{z_1, z_2, \ldots, z_m\}$:

**Step 1 — Compute batch mean:**

$$\mu_B = \frac{1}{m} \sum_{i=1}^{m} z_i$$

**Step 2 — Compute batch variance:**

$$\sigma^2_B = \frac{1}{m} \sum_{i=1}^{m} (z_i - \mu_B)^2$$

**Step 3 — Normalize:**

$$\hat{z}_i = \frac{z_i - \mu_B}{\sqrt{\sigma^2_B + \varepsilon}}$$

**Step 4 — Scale and shift:**

$$y_i = \gamma \cdot \hat{z}_i + \beta$$

Here $\varepsilon$ is a small constant (typically $10^{-5}$ or $10^{-8}$) added for numerical stability when $\sigma^2_B = 0$, while $\gamma$ (scale) and $\beta$ (shift) are **learnable parameters** — one pair per feature, trained by backpropagation alongside the layer weights.

### Why Scale and Shift?

After Step 3, every normalised feature has mean $0$ and variance $1$. That stabilises gradients, but forcing every pre-activation to stay inside $[-1, 1]$ can restrict the activation function (for example, keeping inputs strictly in the linear region of sigmoid or $\tanh$).

The learnable parameters $\gamma$ and $\beta$ restore full representational freedom. If the network discovers that a layer works best when a feature has mean $2$ and standard deviation $3$, gradient descent simply learns $\gamma = 3$ and $\beta = 2$ — even recovering the original unnormalised distribution ($\gamma = \sqrt{\sigma^2_B + \varepsilon}$, $\beta = \mu_B$) if optimal.

> Batch normalization does not trap activations at zero mean and unit variance. It decouples the **mean and scale** of a layer's inputs from all upstream weights, letting $\gamma$ and $\beta$ control them directly with just two parameters per feature.

The diagram below shows the four steps of the batch norm forward pass and what each step produces.

![Batch normalization forward pass — normalize, scale, shift](images/batchnorm_forward.png)

### Worked Example

Consider one feature across a mini-batch of $m = 4$ examples with $z = [2.0,\ 4.0,\ 6.0,\ 8.0]$, $\gamma = 2.0$, $\beta = 1.0$, and $\varepsilon = 0$:

1. **Batch mean:**
   $$\mu_B = \frac{2.0 + 4.0 + 6.0 + 8.0}{4} = \frac{20.0}{4} = 5.0$$

2. **Batch variance:**
   $$\sigma^2_B = \frac{(2 - 5)^2 + (4 - 5)^2 + (6 - 5)^2 + (8 - 5)^2}{4} = \frac{9 + 1 + 1 + 9}{4} = \frac{20}{4} = 5.0$$
   $$\sqrt{\sigma^2_B} = \sqrt{5.0} \approx 2.2361$$

3. **Normalize:**
   $$\hat{z}_1 = \frac{2 - 5}{2.2361} \approx -1.342, \quad \hat{z}_2 = \frac{4 - 5}{2.2361} \approx -0.447$$
   $$\hat{z}_3 = \frac{6 - 5}{2.2361} \approx +0.447, \quad \hat{z}_4 = \frac{8 - 5}{2.2361} \approx +1.342$$
   Check: $\text{mean}(\hat{z}) = 0$ and $\text{var}(\hat{z}) = 1$.

4. **Scale and shift ($y_i = 2.0\,\hat{z}_i + 1.0$):**
   $$y_1 = 2.0(-1.342) + 1.0 = -1.684, \quad y_2 = 2.0(-0.447) + 1.0 = 0.106$$
   $$y_3 = 2.0(+0.447) + 1.0 = 1.894, \quad y_4 = 2.0(+1.342) + 1.0 = 3.684$$

The output vector is $y = [-1.684,\ 0.106,\ 1.894,\ 3.684]$ (or $[-1.683,\ 0.106,\ 1.894,\ 3.683]$ without intermediate rounding), whose mean is $\beta = 1.0$ and standard deviation is $\gamma = 2.0$.

---

## Part 3: Batch Norm at Inference

During training, batch normalization uses the mean and variance of the current mini-batch. This works because every training step processes a batch of multiple examples.

At inference, predictions are frequently made **one example at a time** ($m = 1$). Computing batch statistics on a single example fails completely: the mean of one number is that number itself, giving $z_1 - \mu_B = 0$ and $\sigma^2_B = 0$ — every input would collapse to $\beta$! Even with larger test batches, predictions for one sample should never depend on which other test samples happened to be in its batch.

The solution is to maintain **exponential moving averages** (running statistics) throughout training:

$$\mu_{\text{run}} \leftarrow \alpha \cdot \mu_{\text{run}} + (1 - \alpha) \cdot \mu_B$$

$$\sigma^2_{\text{run}} \leftarrow \alpha \cdot \sigma^2_{\text{run}} + (1 - \alpha) \cdot \sigma^2_B$$

where $\alpha$ is a smoothing momentum (typically $0.9$, or `momentum=0.1` in PyTorch's $(1 - \text{momentum})\mu_{\text{run}} + \text{momentum}\cdot\mu_B$ convention). After training, $\mu_{\text{run}}$ and $\sigma^2_{\text{run}}$ are frozen estimates of the population statistics.

### Worked Example — Running Mean Update

Starting with $\mu_{\text{run}} = 0$ and $\alpha = 0.9$, suppose two mini-batches yield $\mu_{B_1} = 5.0$ and $\mu_{B_2} = 4.0$:

- **After batch 1:** $\mu_{\text{run}} = 0.9(0) + 0.1(5.0) = 0.50$
- **After batch 2:** $\mu_{\text{run}} = 0.9(0.50) + 0.1(4.0) = 0.45 + 0.40 = 0.85$

Over hundreds of mini-batches, $\mu_{\text{run}}$ and $\sigma^2_{\text{run}}$ converge smoothly to the dataset mean and variance. At inference, batch norm becomes a fixed linear transformation:

$$\text{Training: } \hat{z}_i = \frac{z_i - \mu_B}{\sqrt{\sigma^2_B + \varepsilon}} \qquad \text{Inference: } \hat{z}_i = \frac{z_i - \mu_{\text{run}}}{\sqrt{\sigma^2_{\text{run}} + \varepsilon}}$$

> This is why PyTorch requires explicitly calling `model.train()` during training and `model.eval()` before evaluation. Forgetting `model.eval()` leaves batch norm computing noisy mini-batch statistics on test inputs — producing inconsistent or collapsed predictions.

---

## Part 4: Placement, CNNs, and Limitations

### Before vs After Activation

In the original paper (Ioffe & Szegedy, 2015), Batch Normalization is placed **before the non-linearity** — immediately after the linear/convolutional layer:

$$z^{(l)} = W^{(l)} a^{(l-1)}, \qquad a^{(l)} = f\!\big(\text{BN}(z^{(l)})\big)$$

Notice that the layer bias $b^{(l)}$ becomes redundant when followed immediately by $\text{BN}$: adding a constant $b^{(l)}$ shifts every $z_i$ and $\mu_B$ by the same amount, so $z_i - \mu_B$ cancels $b^{(l)}$ completely, and $\beta$ takes over the shift role. In practice, placing BN after ReLU can also work well, though pre-activation placement remains the standard default in ResNets.

### Batch Norm in Convolutional Networks

For an image feature map of shape $(N, C, H, W)$, each of the $C$ channels represents a single feature detector applied across $H \times W$ spatial locations. BatchNorm2d therefore normalises **per channel** across the batch and both spatial dimensions $(N \times H \times W$ values per channel), learning one $\gamma_c$ and one $\beta_c$ per channel.

### Secondary Benefits and Limitations

- **Smoother optimisation & higher learning rates:** Because activations cannot explode across layers, networks tolerate larger learning rates and depend less on careful initialisation.
- **Mild regularisation:** Each sample's normalised value depends slightly on the random company in its mini-batch, adding gentle noise similar to regularisation (**Note 07**).
- **When Batch Norm struggles:** When mini-batch sizes are very small (e.g. $m = 2$ or $4$ on large images) or sequence lengths vary across samples (as in NLP and Transformers), batch statistics become noisy or ill-defined across padding. Those settings motivate **Layer Normalization** (**Note 27**), which normalises across the feature dimension of each single example independently.

---

## Summary

- Internal covariate shift is the continuous drift in each layer's input distribution as upstream weights update, slowing training and destabilising deep networks
- Batch normalization standardises mini-batch pre-activations to zero mean and unit variance ($\hat{z}_i = (z_i - \mu_B)/\sqrt{\sigma^2_B + \varepsilon}$), then applies learnable scale $\gamma$ and shift $\beta$ ($y_i = \gamma \hat{z}_i + \beta$)
- The learnable parameters $\gamma$ and $\beta$ restore full representational freedom, letting the network learn optimal feature scales instead of fixing them at mean $0$ and variance $1$
- During training, batch norm tracks exponential moving averages $\mu_{\text{run}}$ and $\sigma^2_{\text{run}}$; at inference (`model.eval()`), it uses those fixed running statistics so predictions are deterministic even for single inputs ($m = 1$)
- Batch norm typically sits after linear/conv layers (making biases redundant) and normalises per channel in CNNs, while small batches or variable-length sequences motivate Layer Normalization (**Note 27**)
