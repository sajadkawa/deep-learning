import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
fig.patch.set_facecolor('white')

LABEL = '#111111'
SUB = '#374151'
BERT_F = '#dbeafe'; BERT_B = '#2563eb'
GPT_F = '#dcfce7'; GPT_B = '#15803d'
MASK_F = '#f3f4f6'; MASK_B = '#9ca3af'

tokens_b = ['[CLS]', 'The', '[MASK]', 'sat']
tokens_g = ['<sos>', 'The', 'cat', 'sat']

# Panel 1: BERT (Bidirectional attention)
ax = axes[0]
ax.set_facecolor('white')
ax.set_xlim(-0.5, 3.5); ax.set_ylim(-0.95, 4.3); ax.axis('off')
ax.set_title('BERT — Bidirectional Encoder (MLM)', fontsize=11, fontweight='bold', color=LABEL, pad=8)

for i in range(4):
    for j in range(4):
        ax.add_patch(mpatches.Rectangle((j - 0.42, 3 - i - 0.42), 0.84, 0.84,
                                        facecolor=BERT_F, edgecolor=BERT_B, lw=1.2))
        ax.text(j, 3 - i, '✓', ha='center', va='center', fontsize=11, color=BERT_B, fontweight='bold')

for idx, tok in enumerate(tokens_b):
    ax.text(idx, 3.72, tok, ha='center', va='center', fontsize=8.5, fontweight='bold', color=LABEL)
    ax.text(-0.55, 3 - idx, tok, ha='right', va='center', fontsize=8.5, fontweight='bold', color=LABEL)

ax.text(1.5, -0.72, 'Every token attends left & right — predicts [MASK] from full context',
        ha='center', va='center', fontsize=8.2, color=BERT_B, style='italic')

# Panel 2: GPT (Causal attention)
ax2 = axes[1]
ax2.set_facecolor('white')
ax2.set_xlim(-0.5, 3.5); ax2.set_ylim(-0.95, 4.3); ax2.axis('off')
ax2.set_title('GPT — Causal Decoder (Next-Token Prediction)', fontsize=11, fontweight='bold', color=LABEL, pad=8)

for i in range(4):
    for j in range(4):
        allowed = (j <= i)
        fc = GPT_F if allowed else MASK_F
        ec = GPT_B if allowed else MASK_B
        sym = '✓' if allowed else '−∞'
        col = GPT_B if allowed else '#dc2626'
        ax2.add_patch(mpatches.Rectangle((j - 0.42, 3 - i - 0.42), 0.84, 0.84,
                                         facecolor=fc, edgecolor=ec, lw=1.2))
        ax2.text(j, 3 - i, sym, ha='center', va='center', fontsize=10.5, color=col, fontweight='bold')

for idx, tok in enumerate(tokens_g):
    ax2.text(idx, 3.72, tok, ha='center', va='center', fontsize=8.5, fontweight='bold', color=LABEL)
    ax2.text(-0.55, 3 - idx, tok, ha='right', va='center', fontsize=8.5, fontweight='bold', color=LABEL)

ax2.text(1.5, -0.72, 'Future tokens masked (−∞) — predicts next token left-to-right',
         ha='center', va='center', fontsize=8.2, color=GPT_B, style='italic')

fig.suptitle('BERT vs GPT — Attention Masking and Pre-Training Paradigm',
             fontsize=12, fontweight='bold', color=LABEL, y=0.99)
plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), '..', 'images', 'bert_vs_gpt.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved bert_vs_gpt.png')
