import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, axes = plt.subplots(1, 2, figsize=(13, 9))
fig.patch.set_facecolor('white')

ATTN_F = '#dbeafe'; ATTN_B = '#2563eb'
MATTN_F= '#fce7f3'; MATTN_B= '#9d174d'
CATTN_F= '#dcfce7'; CATTN_B= '#15803d'
FFN_F  = '#fef3c7'; FFN_B  = '#b45309'
NORM_F = '#f3f4f6'; NORM_B = '#9ca3af'
IO_F   = '#f9fafb'; IO_B   = '#6b7280'
ARROW  = '#9ca3af'
RES    = '#374151'
LABEL  = '#111111'
DIM    = '#6b7280'

configs = [
    # Encoder — bottom to top
    [
        {'label': 'Input +\nPositional Encoding', 'fill': IO_F,    'border': IO_B},
        {'label': 'Multi-Head\nSelf-Attention',    'fill': ATTN_F,  'border': ATTN_B,
         'note': 'Q = K = V\n(same sequence)'},
        {'label': 'Add & Norm',                    'fill': NORM_F,  'border': NORM_B},
        {'label': 'Feed-Forward\nNetwork',         'fill': FFN_F,   'border': FFN_B},
        {'label': 'Add & Norm',                    'fill': NORM_F,  'border': NORM_B},
        {'label': 'Encoder Output',                'fill': IO_F,    'border': IO_B,
         'note': '→ K, V for\ncross-attention'},
    ],
    # Decoder — bottom to top
    [
        {'label': 'Output (shifted) +\nPositional Encoding', 'fill': IO_F,    'border': IO_B},
        {'label': 'Masked Multi-Head\nSelf-Attention',        'fill': MATTN_F, 'border': MATTN_B,
         'note': 'masked: cannot\nattend to future'},
        {'label': 'Add & Norm',                               'fill': NORM_F,  'border': NORM_B},
        {'label': 'Multi-Head\nCross-Attention',              'fill': CATTN_F, 'border': CATTN_B,
         'note': 'Q from decoder\nK, V from encoder'},
        {'label': 'Add & Norm',                               'fill': NORM_F,  'border': NORM_B},
        {'label': 'Feed-Forward\nNetwork',                    'fill': FFN_F,   'border': FFN_B},
        {'label': 'Add & Norm',                               'fill': NORM_F,  'border': NORM_B},
        {'label': 'Linear + Softmax\n→ Output Logits',        'fill': IO_F,    'border': IO_B},
    ],
]
titles = ['Encoder Layer', 'Decoder Layer']

# Residual pairs: (start_idx, end_idx) — skip connection from layer[start] to layer[end]
residuals = [
    [(0, 2), (2, 4)],                    # encoder
    [(0, 2), (2, 4), (4, 6)],            # decoder
]

BW = 3.0
BH = 0.72
SP = 1.05   # vertical spacing
CX = 2.2

for ax, title, config, res_pairs in zip(axes, titles, configs, residuals):
    ax.set_facecolor('white')
    n = len(config)
    ax.set_xlim(0, 4.5)
    ax.set_ylim(-0.3, n * SP + 0.5)
    ax.axis('off')

    # Draw boxes bottom to top
    for i, layer in enumerate(config):
        cy = i * SP + BH/2
        ax.add_patch(mpatches.FancyBboxPatch(
            (CX - BW/2, cy - BH/2), BW, BH,
            boxstyle='round,pad=0.06',
            facecolor=layer['fill'], edgecolor=layer['border'],
            linewidth=1.4, zorder=3))
        ax.text(CX, cy, layer['label'], ha='center', va='center',
                fontsize=8.5, fontweight='bold', color=LABEL, zorder=4)

        # Side note
        if 'note' in layer:
            ax.text(CX + BW/2 + 0.12, cy, layer['note'],
                    ha='left', va='center', fontsize=7, color=DIM, style='italic')

        # Arrow to next layer
        if i < n - 1:
            ax.annotate('', xy=(CX, (i+1)*SP),
                        xytext=(CX, cy + BH/2),
                        arrowprops=dict(arrowstyle='->', color=ARROW, lw=1.3))

    # Residual connections — left side bracket
    for (s, e) in res_pairs:
        y1 = s * SP + BH/2
        y2 = e * SP + BH/2
        bx = CX - BW/2 - 0.28
        ax.plot([bx, bx], [y1, y2], color=RES, lw=1.1, zorder=2)
        ax.plot([bx, CX - BW/2], [y1, y1], color=RES, lw=1.1, zorder=2)
        ax.annotate('', xy=(CX - BW/2, y2),
                    xytext=(bx, y2),
                    arrowprops=dict(arrowstyle='->', color=RES, lw=1.1))
        ax.text(bx - 0.06, (y1 + y2)/2, 'residual',
                ha='right', va='center', fontsize=6.5, color=RES, rotation=90)

    ax.set_title(title, fontsize=11, fontweight='bold', color=LABEL, pad=10)

# ── Legend below both panels ──────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=ATTN_F,  edgecolor=ATTN_B,  label='Self-attention  (Q = K = V, same sequence)'),
    mpatches.Patch(facecolor=MATTN_F, edgecolor=MATTN_B, label='Masked self-attention  (future tokens hidden)'),
    mpatches.Patch(facecolor=CATTN_F, edgecolor=CATTN_B, label='Cross-attention  (Q from decoder, K/V from encoder)'),
    mpatches.Patch(facecolor=FFN_F,   edgecolor=FFN_B,   label='Feed-forward network  (applied per position)'),
    mpatches.Patch(facecolor=NORM_F,  edgecolor=NORM_B,  label='Add & Norm  (residual connection + layer normalisation)'),
]
fig.legend(handles=legend_items, loc='lower center', ncol=2, fontsize=9,
           framealpha=0.97, edgecolor='#d1d5db',
           bbox_to_anchor=(0.5, 0.0), bbox_transform=fig.transFigure,
           borderpad=0.8, labelspacing=0.55)

fig.suptitle('Transformer Architecture — Encoder and Decoder Layers',
             fontsize=12, fontweight='bold', color=LABEL, y=0.98)

plt.tight_layout(rect=[0, 0.14, 1, 0.96])

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'transformer_architecture.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved transformer_architecture.png')
