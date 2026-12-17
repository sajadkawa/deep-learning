# Deep Learning — Syllabus

Postgraduate level course.

---

## Unit I — Foundations of Neural Networks

### 01 — AI Foundations, ML Paradigms & Deep Learning
- What is AI — rational agents, Norvig & Russell's definition
- Symbolic AI and expert systems — the knowledge bottleneck
- Search and planning — state spaces, where it works, state space explosion
- Traditional programming vs machine learning — rules vs learned patterns
- Types of learning: supervised, unsupervised, reinforcement
- Types of tasks: classification, regression, clustering
- Data fundamentals — sample, feature, label, variable types
- ML vs Deep Learning — feature engineering vs feature learning
- Why DL became viable around 2012 — data, GPU compute, algorithms

### 02 — Biological Neuron → McCulloch-Pitts Unit → Perceptron
- Biological neuron — structure and all-or-nothing firing principle
- McCulloch-Pitts neuron — binary logic, fixed weights, hard threshold, no learning
- McCulloch-Pitts as a logic gate — AND, OR, NOT with worked examples
- Perceptron — learnable weights, bias, step function, learning rule
- Decision boundary as a straight line — geometry of the neuron formula
- Bias shifts the decision boundary freely away from the origin
- Why non-linear activation is necessary — the linearity collapse problem
- Full OR training trace — convergence demonstrated with real numbers
- XOR failure — a single perceptron can only solve linearly separable problems

### 03 — Multilayer Perceptron (MLP)
- Why a single perceptron fails on XOR — linear boundary insufficient
- MLP architecture: input layer, hidden layers, output layer
- Forward pass: z = Wᵀx + b, a = f(z), layer by layer
- Representation power — each layer learns increasingly abstract features
- Universal approximation theorem — existence vs. practice, and depth vs. width
- XOR solved with a 2-layer MLP — worked example and feature space warping
- The credit assignment problem — why the perceptron rule fails on hidden layers

### 04 — Activation Functions
- Why activation must be non-linear — without it depth is meaningless
- Sigmoid — range (0,1), vanishing gradient problem
- Tanh — zero-centred, still saturates
- ReLU — sparse activation, dying ReLU problem
- Leaky ReLU — fixing dying ReLU
- Softmax — probability distribution for multiclass output
- How to choose activation function per layer

### 05 — Loss Functions
- What a loss function measures — distance between prediction and truth
- MSE — regression, penalises large errors heavily
- Binary Cross-Entropy — binary classification
- Categorical Cross-Entropy — multiclass classification
- Why cross-entropy outperforms MSE for classification — gradient behaviour
- Loss as the signal that drives all learning

### 06 — Gradient Descent and Backpropagation
- Loss surface — parameters form a landscape, training finds the minimum
- Gradient descent: w ← w − η∇L
- Learning rate — too large overshoots, too small converges slowly
- Batch GD vs Stochastic GD vs Mini-batch GD
- Backpropagation — chain rule applied layer by layer to compute ∂L/∂w
- Forward pass computes predictions; backward pass computes gradients
- Vanishing gradients — early layers learn slowly
- Exploding gradients — gradient clipping as fix

### 07 — Overfitting, Underfitting & Bias-Variance Tradeoff
- Overfitting — memorises training data, fails on unseen data
- Underfitting — model too simple, high bias
- Bias-variance tradeoff — complexity reduces bias but increases variance
- Training, validation, test sets — roles and why all three are needed
- Learning curves — diagnosing fit from training vs validation loss
- Regularization: L1, L2, early stopping
- Dropout — placement, rates, training vs inference mode

### 08 — Learning Mechanisms: Hebbian, Competitive, Boltzmann
- Hebbian learning — neurons that fire together wire together
- Competitive learning — winner-takes-all, basis of clustering and SOM
- Boltzmann learning — probabilistic energy-based network
- How these differ from the perceptron rule — no error signal, no labeled data
- Where each appears in modern networks

---

## Unit II — Training Deep Networks

### 09 — Deep Feedforward Network Architectures
- What makes a network "deep" — depth vs width, representational hierarchy
- Feedforward architecture — layers, connections, information flow
- Depth and width tradeoffs — when to go deeper vs wider
- Parameter count — how depth and width affect model size
- Computational graph — nodes, edges, forward evaluation order
- Universal approximation revisited — depth gives exponential efficiency over width
- Practical architecture design — input/output layer sizing, hidden layer choices

### 10 — Weight Initialization Methods
- Why initialization matters — symmetry breaking, gradient flow at the start
- Zero initialization failure — all neurons learn the same thing
- Random initialization — breaks symmetry but scale matters
- Xavier/Glorot initialization — variance scaled to fan-in and fan-out
- He initialization — variance scaled for ReLU networks
- Effect of bad initialization on vanishing and exploding gradients

### 11 — Batch Normalization
- Internal covariate shift — why layer inputs shift during training
- Batch normalization — normalize, scale, shift per mini-batch
- Learnable γ and β — restoring representational freedom after normalization
- Batch norm at inference — running mean and variance, model.eval()

### 12 — Optimization Algorithms: SGD, Adam, RMSProp
- Limitations of vanilla gradient descent — saddle points, ravines, slow convergence
- Momentum — accumulating gradient history to accelerate learning
- RMSProp — adaptive learning rate per parameter using gradient magnitude
- Adam — combines momentum and RMSProp, bias correction
- Learning rate schedules — step decay, cosine annealing
- Choosing an optimizer in practice

### 13 — Hyperparameter Tuning
- What counts as a hyperparameter — learning rate, batch size, epochs, architecture choices
- Learning rate — most critical hyperparameter, effect on convergence
- Batch size — effect on gradient noise, generalization, and compute
- Epochs and early stopping — when to stop training
- Grid search vs random search vs manual tuning
- Practical tuning workflow — what to tune first and why

### 14 — Model Evaluation: Metrics
- Why accuracy alone is insufficient — class imbalance problem
- Confusion matrix — TP, TN, FP, FN
- Precision and recall — tradeoff and when each matters
- F1 score — harmonic mean of precision and recall
- ROC curve and AUC — threshold-independent performance measure
- Choosing the right metric for the task

### 15 — Hopfield Network
- Associative memory — retrieving a pattern from a partial or noisy input
- Hopfield network architecture — fully connected, symmetric weights, no self-connections
- Energy function — how the network settles into stable states
- Hebbian weight rule for storing patterns
- Synchronous vs asynchronous update
- Storage capacity — why the network degrades beyond ~0.14N patterns

### 16 — Boltzmann Machine
- Stochastic neurons — probabilistic firing, temperature parameter
- Boltzmann distribution — probability of a state proportional to e^(−E/T)
- Visible and hidden units — learning a generative model of data
- Contrastive Hebbian learning — positive and negative phase
- Restricted Boltzmann Machine (RBM) — tractable training, no hidden-to-hidden connections
- RBMs as building blocks of deep belief networks

### 17 — Kohonen's Self-Organizing Feature Maps
- Unsupervised topology-preserving mapping — neighbourhood structure preserved
- SOM architecture — input layer, competitive output layer (map grid)
- Winner-takes-all selection — best matching unit (BMU)
- Neighbourhood function — Gaussian decay, updating BMU and neighbours
- Learning rate and neighbourhood decay over time
- What a trained SOM represents — topographic map of input space

### 18 — Associative Memory
- Auto-associative memory — pattern completes itself from partial input
- Hetero-associative memory — one pattern retrieves a different stored pattern
- Hebbian storage rule for associative memories
- Retrieval dynamics — convergence to stored attractor
- Performance measures — storage capacity, error correction ability, crosstalk
- Relationship to Hopfield networks and modern attention mechanisms

---

## Unit III — Convolutional Neural Networks

### 19 — Introduction to Convolutional Neural Networks
- Why fully connected networks fail on images — parameter explosion and loss of spatial structure
- Local receptive fields — each neuron connects to a small patch, not the whole image
- Parameter sharing — the same filter applied at every position reduces weights from N×k² to k²
- The convolution operation — element-wise multiply and sum at each position
- Translation invariance — parameter sharing makes the same filter detect features anywhere
- Hierarchical feature learning — edges → shapes → parts → objects across layers

### 20 — CNN Architecture: Convolutional, Pooling, and Fully Connected Layers
- Convolutional layer — output size formula, stride, padding, bias, activation
- Multiple filters and the depth dimension — K filters produce a volume of depth K
- Parameter count for conv layers — (F×F×C_in + 1) × K, independent of spatial size
- Pooling layers — max pooling, average pooling, output size, zero learnable parameters
- Flattening and fully connected layers — collapsing the feature volume for prediction
- Full forward pass worked example — conv → ReLU → pool → flatten → FC → softmax
- Receptive field growth — stacking 3×3 filters vs one large filter

### 21 — Transfer Learning and Pre-trained Models
- Why training from scratch is expensive — data scarcity and compute cost
- What transfers — early layers learn universal features, late layers are task-specific
- Feature extraction — freeze the backbone, train only a new classification head
- Fine-tuning — unfreeze top layers and continue training at a low learning rate
- VGG16 — uniform 3×3 filter design, 138M parameters, 89% in FC layers
- ResNet and residual connections — output = F(x) + x, gradient highway, degradation problem solved
- When to use transfer learning vs train from scratch — dataset size and domain similarity

### 22 — Data Augmentation
- Why augmentation helps — artificially increases effective training set size
- Augmentation as regularisation — prevents memorisation, forces transformation-invariant features
- Geometric transforms — horizontal flip, rotation, random crop, scale
- Colour transforms — brightness, contrast, saturation, hue jitter
- Augmentation at training time only — test set uses deterministic preprocessing
- Test-time augmentation (TTA) — inference technique, not a training technique

### 23 — Case Studies: Image Classification and Object Detection
- Image classification pipeline — conv blocks → feature volume → flatten → FC → softmax → argmax
- From classification to detection — adding localisation, variable output size, two simultaneous tasks
- Bounding boxes as regression targets — corner and centre formats, smooth L1 loss
- Sliding window detection — exhaustive but computationally prohibitive
- Region proposal networks — anchor boxes, two-stage detection (Faster R-CNN)
- YOLO — S×S grid, single forward pass, confidence = P(object) × IoU
- IoU and non-maximum suppression — measuring box quality and removing duplicates

---

## Unit IV — Recurrent Networks and Sequence Models

### 24 — Recurrent Neural Networks
- Why feedforward networks fail on sequences — variable length, no memory across steps
- RNN architecture — hidden state recurrence and weight sharing across time
- Forward pass through time — unrolling the recurrence step by step
- Backpropagation through time (BPTT) — gradients flowing back across unrolled steps
- Vanishing gradient in RNNs — why long-range dependencies fade
- Sequence task types and applications — one-to-many, many-to-one, many-to-many

### 25 — LSTM and GRU
- Why vanilla RNNs fail on long sequences — unstable repeated Jacobian products
- LSTM architecture — cell state highway plus forget, input, and output gates
- LSTM forward pass — worked example through gates and cell state update
- GRU — simplified gating with update and reset gates, no separate cell state
- LSTM vs GRU — parameter count, capacity, and compute tradeoffs

### 26 — Encoder-Decoder Architectures
- Sequence-to-sequence problem — mapping variable-length input and output sequences
- Encoder — compressing the input sequence into a fixed-length context vector
- Decoder — generating the target sequence step by step from the context vector
- Forward pass worked example — tracing encoder and decoder hidden states
- Bottleneck problem — why a single context vector loses information on long inputs
- Applications — machine translation, summarisation, image captioning

### 27 — Transformers and Attention Mechanism
- Attention motivation — overcoming the seq2seq bottleneck and RNN sequential computation
- High-level architecture — encoder and decoder stacks ($N = 6$), embeddings, token paths
- Self-attention and Q, K, V framework — retrieval intuition and learned projections
- Scaled dot-product attention — 6-step trace, $\sqrt{d_k}$ variance scaling, matrix form, complexity
- Multi-head attention — parallel subspaces concatenated and projected via $W^O$
- Positional encoding — sinusoidal position fingerprints added at input
- Encoder block — residual connections, LayerNorm, and position-wise FFN
- Decoder, causal masking, cross-attention, and output Linear + Softmax
- Why Transformers replaced RNNs — parallelism, $O(1)$ path length, $O(T^2)$ tradeoff, variants

### 28 — Attention and Memory Models
- Soft vs hard attention — differentiable weighted average vs discrete selection
- Self-attention — intra-sequence weighting and representation mixing
- Memory-augmented networks — decoupling computation from external read/write memory
- Neural Turing Machine — controller plus content- and location-based differentiable memory access
- Attention as associative memory — soft content-addressable lookup

---

## Unit V — Generative and Unsupervised Models

### 29 — Autoencoders
- Learning without labels — unsupervised representation learning
- Autoencoder architecture and bottleneck — encoder compression and decoder reconstruction
- Reconstruction loss — MSE and binary cross-entropy objectives
- Sparse autoencoder — L1 / KL sparsity penalties on latent activations
- Denoising autoencoder — reconstructing clean inputs from corrupted versions
- Applications — dimensionality reduction, anomaly detection, pre-training

### 30 — Variational Autoencoders (VAE)
- Limitation of standard autoencoders — unstructured latent space cannot be sampled cleanly
- VAE encoder — parameterising mean $\mu$ and variance $\sigma^2$ of a latent distribution
- Reparameterisation trick — $z = \mu + \sigma \odot \varepsilon$ enabling gradient flow through sampling
- VAE loss (ELBO) — reconstruction loss plus KL divergence
- KL divergence term — regularising latent posteriors toward $\mathcal{N}(0, I)$
- Generating new samples — sampling $z \sim \mathcal{N}(0, I)$ and decoding

### 31 — Generative Adversarial Networks (GANs)
- Generative modelling problem — learning to sample from complex data distributions
- Generator and Discriminator — competing neural networks in a two-player game
- Minimax objective — value function and alternating training updates
- Training dynamics — Nash equilibrium intuition and non-saturating generator loss
- Training instability — mode collapse, discriminator dominance, vanishing gradients
- Applications — image synthesis, style transfer, data augmentation

---

## Unit VI — Applications and Tools

### 32 — Applications in Computer Vision
- From classification to dense prediction — semantic vs instance segmentation
- Fully convolutional networks — replacing FC layers with convolutions for pixel maps
- U-Net architecture — encoder-decoder with skip connections for precise localisation
- Object detection pipelines — two-stage (R-CNN family) vs one-stage (YOLO, SSD)
- Evaluation metrics — IoU and mAP for detection; pixel accuracy and mIoU for segmentation

### 33 — Applications in NLP
- Text as sequences — tokenisation, subwords, and vocabulary mapping
- Word embeddings and Word2Vec — skip-gram, CBOW, and distributed semantic spaces
- Sentiment analysis — sequence classification with RNNs and Transformers
- Language modelling — next-token prediction and perplexity
- BERT and GPT — bidirectional encoder pre-training vs autoregressive decoder generation

### 34 — Applications in Healthcare
- Medical image analysis — X-ray, MRI, and histology classification and segmentation
- Transfer learning in healthcare — adapting ImageNet models under scarce clinical labels
- Class imbalance in medical data — rare diseases, weighted losses, and recall-focused metrics
- Interpretability — saliency maps and Grad-CAM for clinical trust
- Drug discovery and genomics — sequence and graph models on molecules and DNA/protein sequences

### 35 — Deep Learning Tools: PyTorch, TensorFlow, Keras
- Why frameworks exist — autograd, GPU/TPU acceleration, modular layers
- PyTorch — dynamic define-by-run computation graphs and research workflow
- TensorFlow — static/eager execution (TF2) and production serving
- Keras — high-level API for rapid prototyping
- Common workflow and GPU training — `Dataset`/`DataLoader`, device placement, training loops
