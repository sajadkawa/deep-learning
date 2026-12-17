# 26 — Encoder-Decoder Architectures

---

## Part 1: The Sequence-to-Sequence Problem

**Note 24** introduced the many-to-many encoder–decoder configuration as one of the core sequence task types. A synchronised many-to-many RNN handles tasks where input and output have identical length — for example, part-of-speech tagging outputs one tag per word. Many real-world tasks, however, map between input and output sequences of **different lengths**:

| Task | Input | Output |
|---|---|---|
| Machine translation | `"The cat sat"` ($3$ tokens) | `"Le chat s'est assis"` ($4$ tokens) |
| Summarisation | $500$-word article | $3$-sentence summary |
| Image captioning | $1$ image | Variable-length sentence |

A single RNN cannot handle this directly. Producing one output per input step forces $T' = T$, while reading from only the final hidden state produces only a single output vector.

The solution is to split the model into two specialised networks: an **encoder** that reads the entire input and compresses it into a fixed summary vector, and a **decoder** that generates the variable-length output sequence from that summary.

> The encoder–decoder architecture separates understanding from generation. The encoder reads and compresses; the decoder generates. The two stages communicate through a single **context vector** that carries everything the decoder knows about the input.

---

## Part 2: The Encoder

The **encoder** is an RNN (or LSTM/GRU, **Note 25**) that processes the input sequence $x_1, x_2, \ldots, x_T$ one token at a time:

$$h_t^{(e)} = \tanh\!\left(W_h^{(e)} h_{t-1}^{(e)} + W_x^{(e)} x_t + b_h^{(e)}\right)$$

The superscript $(e)$ marks encoder parameters — the encoder has its own weights, separate from the decoder.

After reading the final input token $x_T$, the encoder's last hidden state becomes the **context vector**:

$$c = h_T^{(e)} \in \mathbb{R}^d$$

When the encoder is an LSTM, both the final hidden state and cell state are passed across:

$$c = \left(h_T^{(e)},\ c_T^{(e)}\right)$$

The diagram below shows the encoder compressing an input sequence into the context vector and passing it to the decoder.

![Encoder-decoder architecture — encoder compresses input, decoder generates output](images/enc_dec_architecture.png)

> The context vector $c$ is the single bridge between encoder and decoder. Every word, relationship, and nuance in the input sentence must fit into $d$ floating-point numbers.

---

## Part 3: The Decoder

The **decoder** is a separate RNN that generates the output sequence $y_1, y_2, \ldots, y_{T'}$ token by token. Its initial state is set to the context vector:

$$h_0^{(d)} = c$$

At each decoding step $t$, the decoder receives the **previous output token** $y_{t-1}$ (starting from a special start token $\langle\text{SOS}\rangle$) and updates its hidden state:

$$h_t^{(d)} = \tanh\!\left(W_h^{(d)} h_{t-1}^{(d)} + W_y^{(d)} y_{t-1} + b_h^{(d)}\right)$$

A linear output projection and softmax produce a probability distribution over the target vocabulary:

$$\hat{y}_t = \text{softmax}\!\left(W_o h_t^{(d)} + b_o\right)$$

Generation continues until the decoder emits an end-of-sequence token $\langle\text{EOS}\rangle$, letting output length $T'$ vary freely with every input.

### Teacher Forcing

During training, feeding the decoder's own (possibly wrong) prediction $\hat{y}_{t-1}$ into step $t$ causes errors to compound early in training. **Teacher forcing** instead feeds the **ground-truth** previous token $y_{t-1}$ at every training step, keeping gradient updates clean and stable.

At inference, ground-truth target tokens are unavailable, so the decoder must feed back its own predicted tokens. This difference between training and inference creates a **train–test mismatch** (exposure bias) if early predictions drift.

### Decoding at Inference: Greedy vs Beam Search

At each inference step, $\hat{y}_t$ assigns probabilities to every token in the vocabulary:

- **Greedy decoding** simply picks $\arg\max \hat{y}_t$ at each step. It is fast, but a slightly suboptimal choice at step $1$ cannot be undone if a better full-sentence phrasing exists later.
- **Beam search** keeps the top $B$ (beam width, e.g. $B = 4$) most probable partial sequences at every step, expanding each and pruning back to the best $B$ total log-probabilities until $\langle\text{EOS}\rangle$. This trades $B\times$ compute for higher-quality sequences.

---

## Part 4: Forward Pass — Worked Example

Consider a minimal encoder–decoder with hidden size $d = 2$, scalar inputs ($n = 1$), and scalar regression outputs ($K = 1$, no softmax). The encoder reads $3$ input steps; the decoder generates $2$ output steps.

### Encoder

$$W_h^{(e)} = \begin{bmatrix} 0.4 & 0.1 \\ -0.2 & 0.6 \end{bmatrix}, \quad W_x^{(e)} = \begin{bmatrix} 0.5 \\ -0.3 \end{bmatrix}, \quad b_h^{(e)} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}, \quad h_0^{(e)} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

Input sequence: $x_1 = 1.0,\ x_2 = 0.5,\ x_3 = -1.0$.

Using the exact weights from **Note 24**, the encoder hidden states are:

$$h_1^{(e)} = \begin{bmatrix} 0.4621 \\ -0.2913 \end{bmatrix}, \quad h_2^{(e)} = \begin{bmatrix} 0.3852 \\ -0.3944 \end{bmatrix}, \quad h_3^{(e)} = \begin{bmatrix} -0.3685 \\ -0.0137 \end{bmatrix}$$

The context vector passed to the decoder is:

$$c = h_3^{(e)} = \begin{bmatrix} -0.3685 \\ -0.0137 \end{bmatrix}$$

### Decoder

The decoder starts with $h_0^{(d)} = c$ and uses $\hat{y}_t = W_o h_t^{(d)}$:

$$W_h^{(d)} = \begin{bmatrix} 0.3 & 0.2 \\ 0.1 & 0.4 \end{bmatrix}, \quad W_y^{(d)} = \begin{bmatrix} 0.5 \\ -0.4 \end{bmatrix}, \quad b_h^{(d)} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}, \quad W_o = \begin{bmatrix} 0.6 & 0.8 \end{bmatrix}$$

Start token: $y_0 = 0.0$.

**Decoder step $t = 1$:**

$$z_1^{(d)} = W_h^{(d)} h_0^{(d)} + W_y^{(d)} y_0 = \begin{bmatrix} 0.3 & 0.2 \\ 0.1 & 0.4 \end{bmatrix} \begin{bmatrix} -0.3685 \\ -0.0137 \end{bmatrix} + \begin{bmatrix} 0.5 \\ -0.4 \end{bmatrix}(0.0) = \begin{bmatrix} -0.1133 \\ -0.0423 \end{bmatrix}$$

$$h_1^{(d)} = \tanh\begin{bmatrix} -0.1133 \\ -0.0423 \end{bmatrix} = \begin{bmatrix} -0.1130 \\ -0.0423 \end{bmatrix}$$

$$\hat{y}_1 = W_o h_1^{(d)} = 0.6(-0.1130) + 0.8(-0.0423) = -0.0678 - 0.0338 = -0.1016$$

**Decoder step $t = 2$** (feeding $\hat{y}_1 = -0.1016$ back as $y_1$):

$$z_2^{(d)} = \begin{bmatrix} 0.3 & 0.2 \\ 0.1 & 0.4 \end{bmatrix} \begin{bmatrix} -0.1130 \\ -0.0423 \end{bmatrix} + \begin{bmatrix} 0.5 \\ -0.4 \end{bmatrix}(-0.1016) = \begin{bmatrix} -0.0424 \\ -0.0282 \end{bmatrix} + \begin{bmatrix} -0.0508 \\ 0.0406 \end{bmatrix} = \begin{bmatrix} -0.0932 \\ 0.0124 \end{bmatrix}$$

$$h_2^{(d)} = \tanh\begin{bmatrix} -0.0932 \\ 0.0124 \end{bmatrix} = \begin{bmatrix} -0.0930 \\ 0.0124 \end{bmatrix}$$

$$\hat{y}_2 = 0.6(-0.0930) + 0.8(0.0124) = -0.0558 + 0.0099 = -0.0459$$

The model maps a $3$-step input to a $2$-step output $(-0.1016,\ -0.0459)$ — demonstrating decoupled input and output sequence lengths.

---

## Part 5: The Bottleneck Problem

The context vector $c$ always has fixed dimension $d$, whether the input has $5$ tokens or $500$ tokens. Compressing a short phrase into $d$ numbers is manageable; compressing a full paragraph or document into the exact same $d$ numbers causes severe information loss.

In practice, plain RNN encoder–decoders perform well on short sentences (up to ~20 tokens) and degrade sharply on longer inputs because the decoder never gets to look back at intermediate encoder states $h_1^{(e)}, \ldots, h_{T-1}^{(e)}$.

The diagram below contrasts compressing short, medium, and long sequences through the fixed bottleneck against attention (**Note 27**), which bypasses the bottleneck completely.

![Seq2seq bottleneck — compressing 5, 50, and 500 tokens into fixed c vs direct attention](images/seq2seq_bottleneck.png)

This bottleneck directly motivated **attention** (Bahdanau et al., 2015) and ultimately the **Transformer** (**Note 27**): instead of forcing all information through $c = h_T^{(e)}$, let the decoder attend directly to every encoder hidden state $h_1^{(e)}, \ldots, h_T^{(e)}$ at each decoding step.

> The bottleneck is not a training bug — it is an unavoidable structural limit of squeezing variable-length sequences into one fixed-size vector. Attention solves it by letting the decoder query all encoder states directly.

---

## Part 6: Applications

- **Machine translation:** The encoder reads a sentence in the source language; the decoder generates the translation in the target language, naturally handling different vocabularies, word orders, and sentence lengths.
- **Abstractive summarisation:** The encoder reads a long article; the decoder generates a concise summary. Extreme length asymmetry makes attention essential here.
- **Image captioning:** A CNN acts as the encoder (extracting visual feature vectors or spatial feature maps), and an RNN or Transformer decoder generates a descriptive caption word by word — a cross-modal encoder–decoder pipeline.

---

## Summary

- The encoder–decoder architecture solves variable-length sequence-to-sequence tasks where input length $T$ and output length $T'$ differ
- The encoder reads the entire input sequence and compresses it into a fixed-size context vector $c = h_T^{(e)}$ (or $(h_T^{(e)}, c_T^{(e)})$ for LSTM)
- The decoder initialises with $h_0^{(d)} = c$ and generates one token per step until emitting $\langle\text{EOS}\rangle$, using greedy decoding or beam search at inference
- Teacher forcing feeds ground-truth target tokens during training to prevent compounding errors, trading off against a train–test mismatch at inference
- Because $c$ has fixed size $d$ regardless of input length, long sequences suffer severe information loss — the **bottleneck problem**
- Giving the decoder direct access to all encoder hidden states eliminates the bottleneck and motivates attention and Transformers (**Note 27**)
