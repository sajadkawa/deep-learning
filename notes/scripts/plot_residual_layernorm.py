import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# Residual connection + layer norm around a sub-layer
# Following Alammar: shows the bypass arrow going around the sub-layer,
# then Add & Norm combining the input and output

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
fig.patch.set_facecolor('white')

LABEL  = '#111111'
SUB    = '#374151'
DIM    = '#6b7280'
ARROW  = '#9ca3af'
RES    = '#374151'
ATT_F  = '#dbeafe'; ATT_B = '#2563eb'
FFN_F  = '#fef3c7'; FFN_B = '#b45309'
NRM_F  = '#f3f4f6'; NRM_B = '#9ca3af'
IO_F   = '#f9fafb'; IO_B  = '#6b7280'

def box(ax, cx, cy, w, h, fill, border, label, fs=9, bold=True):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle='round,pad=0.08',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold' if bold else 'normal',
            color=LABEL, zorder=4)

def arr(ax, x1, y1, x2, y2, col=ARROW, lw=1.3):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw))

# ── Panel 1: one sub-layer with residual ──────────────────────────────────────
ax = axes[0]
ax.set_facecolor('white')
ax.set_xlim(0, 5); ax.set_ylim(0, 7); ax.axis('off')
ax.set_title('Residual Connection + Layer Norm', fontsize=10,
             fontweight='bold', color=LABEL, pad=8)

CX = 2.5; BW = 2.4; BH = 0.65

Y_IN   = 1.0
Y_SUB  = 2.8
Y_NORM = 4.4
Y_OUT  = 5.8

box(ax, CX, Y_IN,   BW, BH, IO_F,  IO_B,  'Input  $x$')
box(ax, CX, Y_SUB,  BW, BH, ATT_F, ATT_B, 'Sub-layer\n(Self-Attention or FFN)')
box(ax, CX, Y_NORM, BW, BH, NRM_F, NRM_B, 'Add & Norm\nLayerNorm($x$ + sublayer($x$))', fs=8)
box(ax, CX, Y_OUT,  BW, BH, IO_F,  IO_B,  'Output')

arr(ax, CX, Y_IN   + BH/2, CX, Y_SUB  - BH/2)
arr(ax, CX, Y_SUB  + BH/2, CX, Y_NORM - BH/2)
arr(ax, CX, Y_NORM + BH/2, CX, Y_OUT  - BH/2)

# residual bypass: tap from input, go around left, arrive at Add & Norm
rx = CX - BW/2 - 0.45
ax.plot([CX - BW/2, rx], [Y_IN + 0.2, Y_IN + 0.2], color=RES, lw=1.3)
ax.plot([rx, rx],         [Y_IN + 0.2, Y_NORM],     color=RES, lw=1.3)
ax.annotate('', xy=(CX - BW/2, Y_NORM), xytext=(rx, Y_NORM),
            arrowprops=dict(arrowstyle='->', color=RES, lw=1.3))
ax.text(rx - 0.1, (Y_IN + Y_NORM) / 2, 'residual\n$x$',
        ha='right', va='center', fontsize=8, color=RES,
        rotation=90, style='italic')

ax.text(CX, 0.35,
        'LayerNorm($x$ + sublayer($x$))',
        ha='center', fontsize=9, color=LABEL,
        bbox=dict(facecolor='#fef9c3', edgecolor='#ca8a04',
                  boxstyle='round,pad=0.3', linewidth=1.0))

# ── Panel 2: full encoder layer with both residuals ───────────────────────────
ax2 = axes[1]
ax2.set_facecolor('white')
ax2.set_xlim(0, 5); ax2.set_ylim(0, 7); ax2.axis('off')
ax2.set_title('Full Encoder Layer — Both Sub-layers', fontsize=10,
              fontweight='bold', color=LABEL, pad=8)

CX2 = 2.5
ys = [0.8, 2.0, 3.1, 4.3, 5.4, 6.4]
data = [
    (IO_F,  IO_B,  'Input $x$'),
    (ATT_F, ATT_B, 'Multi-Head\nSelf-Attention'),
    (NRM_F, NRM_B, 'Add & Norm'),
    (FFN_F, FFN_B, 'Feed-Forward\nNetwork'),
    (NRM_F, NRM_B, 'Add & Norm'),
    (IO_F,  IO_B,  'Output'),
]
for i, (y, (f, b, lbl)) in enumerate(zip(ys, data)):
    box(ax2, CX2, y, BW, BH, f, b, lbl, fs=8.5)
    if i < len(ys) - 1:
        arr(ax2, CX2, y + BH/2, CX2, ys[i+1] - BH/2)

# residual 1: input → Add&Norm 1
rx2 = CX2 - BW/2 - 0.45
ax2.plot([CX2 - BW/2, rx2], [ys[0] + 0.2, ys[0] + 0.2], color=RES, lw=1.2)
ax2.plot([rx2, rx2],         [ys[0] + 0.2, ys[2]],       color=RES, lw=1.2)
ax2.annotate('', xy=(CX2 - BW/2, ys[2]), xytext=(rx2, ys[2]),
             arrowprops=dict(arrowstyle='->', color=RES, lw=1.2))
ax2.text(rx2 - 0.1, (ys[0] + ys[2]) / 2, 'residual',
         ha='right', va='center', fontsize=7.5, color=RES, rotation=90, style='italic')

# residual 2: Add&Norm 1 → Add&Norm 2
ax2.plot([CX2 - BW/2, rx2], [ys[2] + 0.2, ys[2] + 0.2], color=RES, lw=1.2)
ax2.plot([rx2, rx2],         [ys[2] + 0.2, ys[4]],       color=RES, lw=1.2)
ax2.annotate('', xy=(CX2 - BW/2, ys[4]), xytext=(rx2, ys[4]),
             arrowprops=dict(arrowstyle='->', color=RES, lw=1.2))
ax2.text(rx2 - 0.1, (ys[2] + ys[4]) / 2, 'residual',
         ha='right', va='center', fontsize=7.5, color=RES, rotation=90, style='italic')

plt.tight_layout()

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'residual_layernorm.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved residual_layernorm.png')
