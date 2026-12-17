import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, ax = plt.subplots(figsize=(6, 9))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 6)
ax.set_ylim(0, 9)
ax.axis('off')

LABEL  = '#111111'
SUB    = '#374151'
DIM    = '#6b7280'
ARROW  = '#9ca3af'
RES    = '#374151'

IO_F   = '#f9fafb'; IO_B   = '#6b7280'
ATTN_F = '#dbeafe'; ATTN_B = '#2563eb'
NORM_F = '#f3f4f6'; NORM_B = '#9ca3af'
FFN_F  = '#fef3c7'; FFN_B  = '#b45309'

CX   = 3.0   # centre x of all boxes
BW   = 2.8   # box width
BH   = 0.65  # box height
SP   = 1.15  # vertical spacing between box centres

def box(cy, fill, border, label, fs=9):
    ax.add_patch(mpatches.FancyBboxPatch(
        (CX - BW/2, cy - BH/2), BW, BH,
        boxstyle='round,pad=0.08',
        facecolor=fill, edgecolor=border, linewidth=1.6, zorder=3))
    ax.text(CX, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=LABEL, zorder=4)

def arr(y1, y2, col=ARROW):
    ax.annotate('', xy=(CX, y2), xytext=(CX, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=1.3))

# ── Boxes bottom to top ────────────────────────────────────────────────────────
# y centres
Y_IN    = 1.0
Y_ATTN  = 2.6
Y_NORM1 = 3.75
Y_FFN   = 5.0
Y_NORM2 = 6.15
Y_OUT   = 7.5

box(Y_IN,    IO_F,   IO_B,   'Input\n(embeddings + positional encoding)', fs=8.5)
box(Y_ATTN,  ATTN_F, ATTN_B, 'Multi-Head\nSelf-Attention', fs=9)
box(Y_NORM1, NORM_F, NORM_B, 'Add & Norm', fs=9)
box(Y_FFN,   FFN_F,  FFN_B,  'Feed-Forward Network\n(per position)', fs=8.5)
box(Y_NORM2, NORM_F, NORM_B, 'Add & Norm', fs=9)
box(Y_OUT,   IO_F,   IO_B,   'Output\n(contextualised representations)', fs=8.5)

# ── Main flow arrows ───────────────────────────────────────────────────────────
arr(Y_IN    + BH/2, Y_ATTN  - BH/2)
arr(Y_ATTN  + BH/2, Y_NORM1 - BH/2)
arr(Y_NORM1 + BH/2, Y_FFN   - BH/2)
arr(Y_FFN   + BH/2, Y_NORM2 - BH/2)
arr(Y_NORM2 + BH/2, Y_OUT   - BH/2)

# ── Residual connection 1: input → Add & Norm 1 ───────────────────────────────
rx1 = CX - BW/2 - 0.45
# tap off input box
ax.plot([CX - BW/2, rx1], [Y_IN + BH/2 - 0.1, Y_IN + BH/2 - 0.1],
        color=RES, lw=1.2, zorder=2)
# vertical up to norm1 level
ax.plot([rx1, rx1], [Y_IN + BH/2 - 0.1, Y_NORM1],
        color=RES, lw=1.2, zorder=2)
# horizontal into Add & Norm 1
ax.annotate('', xy=(CX - BW/2, Y_NORM1), xytext=(rx1, Y_NORM1),
            arrowprops=dict(arrowstyle='->', color=RES, lw=1.2))
ax.text(rx1 - 0.08, (Y_IN + Y_NORM1) / 2, 'residual',
        ha='right', va='center', fontsize=7.5, color=RES,
        rotation=90, style='italic')

# ── Residual connection 2: Add & Norm 1 → Add & Norm 2 ───────────────────────
rx2 = CX - BW/2 - 0.45
ax.plot([CX - BW/2, rx2], [Y_NORM1 + BH/2 - 0.1, Y_NORM1 + BH/2 - 0.1],
        color=RES, lw=1.2, zorder=2)
ax.plot([rx2, rx2], [Y_NORM1 + BH/2 - 0.1, Y_NORM2],
        color=RES, lw=1.2, zorder=2)
ax.annotate('', xy=(CX - BW/2, Y_NORM2), xytext=(rx2, Y_NORM2),
            arrowprops=dict(arrowstyle='->', color=RES, lw=1.2))
ax.text(rx2 - 0.08, (Y_NORM1 + Y_NORM2) / 2, 'residual',
        ha='right', va='center', fontsize=7.5, color=RES,
        rotation=90, style='italic')

# ── Self-attention note ────────────────────────────────────────────────────────
ax.text(CX + BW/2 + 0.12, Y_ATTN, 'Q = K = V\n(same sequence)',
        ha='left', va='center', fontsize=7.5, color=DIM, style='italic')

# ── ×N repeat brace on right ──────────────────────────────────────────────────
bx = CX + BW/2 + 0.55
y_bot = Y_IN - BH/2 + 0.1
y_top = Y_NORM2 + BH/2 - 0.1
ax.plot([bx, bx], [y_bot, y_top], color=ARROW, lw=1.2)
ax.plot([bx, CX + BW/2], [y_bot, y_bot], color=ARROW, lw=1.2)
ax.plot([bx, CX + BW/2], [y_top, y_top], color=ARROW, lw=1.2)
ax.text(bx + 0.1, (y_bot + y_top) / 2, '× N\nlayers',
        ha='left', va='center', fontsize=8, color=SUB, fontweight='bold')

ax.set_title('Transformer Encoder Block', fontsize=12,
             fontweight='bold', color=LABEL, pad=10)

# ── Legend ─────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=ATTN_F, edgecolor=ATTN_B,
                   label='Multi-head self-attention'),
    mpatches.Patch(facecolor=FFN_F,  edgecolor=FFN_B,
                   label='Feed-forward network (applied per position)'),
    mpatches.Patch(facecolor=NORM_F, edgecolor=NORM_B,
                   label='Add & Norm — residual connection + layer normalisation'),
]
fig.legend(handles=legend_items, loc='lower center', ncol=1, fontsize=9,
           framealpha=0.97, edgecolor='#d1d5db',
           bbox_to_anchor=(0.5, 0.0), bbox_transform=fig.transFigure,
           borderpad=0.7, labelspacing=0.45)

plt.subplots_adjust(bottom=0.14)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'transformer_encoder_block.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved transformer_encoder_block.png')
