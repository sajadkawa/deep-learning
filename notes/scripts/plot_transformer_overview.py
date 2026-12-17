import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.patch.set_facecolor('white')

LABEL = '#111111'
SUB   = '#374151'
DIM   = '#6b7280'
ARROW = '#9ca3af'

ENC_F = '#dbeafe'; ENC_B = '#2563eb'
DEC_F = '#dcfce7'; DEC_B = '#15803d'
IO_F  = '#f9fafb'; IO_B  = '#6b7280'
ATT_F = '#fce7f3'; ATT_B = '#9d174d'
FFN_F = '#fef3c7'; FFN_B = '#b45309'
NRM_F = '#f3f4f6'; NRM_B = '#9ca3af'

def box(ax, cx, cy, w, h, fill, border, label, fs=9, bold=True):
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle='round,pad=0.08',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold' if bold else 'normal',
            color=LABEL, zorder=4)

def arr(ax, x1, y1, x2, y2, col=ARROW, lw=1.3):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw))

# ── Panel 1: Black box ─────────────────────────────────────────────────────────
ax = axes[0]
ax.set_facecolor('white')
ax.set_xlim(0, 4); ax.set_ylim(0, 6); ax.axis('off')
ax.set_title('The Transformer', fontsize=11, fontweight='bold', color=LABEL, pad=8)

box(ax, 2, 3, 2.6, 1.2, ENC_F, ENC_B, 'Transformer', fs=11)
ax.text(2, 1.8, '"Je suis étudiant"', ha='center', fontsize=9, color=DIM, style='italic')
ax.text(2, 4.4, '"I am a student"', ha='center', fontsize=9, color=DIM, style='italic')
arr(ax, 2, 2.1, 2, 2.4)
arr(ax, 2, 3.6, 2, 4.1)
ax.text(0.3, 3.0, 'input\nsentence', ha='center', fontsize=8, color=DIM)
ax.text(3.7, 3.0, 'output\nsentence', ha='center', fontsize=8, color=DIM)

# ── Panel 2: Encoder/decoder stacks ───────────────────────────────────────────
ax = axes[1]
ax.set_facecolor('white')
ax.set_xlim(0, 5); ax.set_ylim(0, 6); ax.axis('off')
ax.set_title('Encoder / Decoder Stacks', fontsize=11, fontweight='bold', color=LABEL, pad=8)

# 3 encoder boxes stacked (bottom to top: Encoder 1 → Encoder 2 → Encoder 3)
enc_ys = [2.8, 3.7, 4.6]
for i, y in enumerate(enc_ys):
    box(ax, 1.2, y, 1.8, 0.65, ENC_F, ENC_B, f'Encoder {i+1}', fs=8.5)
    if i < len(enc_ys)-1:
        arr(ax, 1.2, y + 0.33, 1.2, enc_ys[i+1] - 0.33)
ax.text(1.2, 5.35, 'Encoders\n(stack of 6)', ha='center', fontsize=8.5, fontweight='bold', color=ENC_B)
ax.text(1.2, 1.85, 'Input\nembeddings', ha='center', fontsize=8, color=DIM)
arr(ax, 1.2, 2.15, 1.2, 2.8 - 0.33)

# 3 decoder boxes stacked (bottom to top: Decoder 1 → Decoder 2 → Decoder 3)
dec_ys = [2.8, 3.7, 4.6]
for i, y in enumerate(dec_ys):
    box(ax, 3.8, y, 1.8, 0.65, DEC_F, DEC_B, f'Decoder {i+1}', fs=8.5)
    if i < len(dec_ys)-1:
        arr(ax, 3.8, y + 0.33, 3.8, dec_ys[i+1] - 0.33)
ax.text(3.8, 5.35, 'Decoders\n(stack of 6)', ha='center', fontsize=8.5, fontweight='bold', color=DEC_B)
ax.text(3.8, 1.85, 'Output\nembeddings', ha='center', fontsize=8, color=DIM)
arr(ax, 3.8, 2.15, 3.8, 2.8 - 0.33)

# arrow from top encoder to decoder stack (K, V)
ax.annotate('', xy=(2.9, 4.6), xytext=(2.1, 4.6),
            arrowprops=dict(arrowstyle='->', color=ENC_B, lw=1.2, linestyle='dashed'))
ax.text(2.5, 4.82, 'K, V', ha='center', fontsize=8, color=ENC_B, fontweight='bold')

# ── Panel 3: Single encoder layer ─────────────────────────────────────────────
ax = axes[2]
ax.set_facecolor('white')
ax.set_xlim(0, 4); ax.set_ylim(0, 6); ax.axis('off')
ax.set_title('Single Encoder Layer', fontsize=11, fontweight='bold', color=LABEL, pad=8)

CX = 2.0
layer_ys   = [1.0, 2.4, 3.6, 4.8]
layer_data = [
    (IO_F,  IO_B,  'Input vectors\n(embeddings + PE)'),
    (ATT_F, ATT_B, 'Self-Attention'),
    (NRM_F, NRM_B, 'Add & Norm'),
    (FFN_F, FFN_B, 'Feed-Forward\nNetwork'),
]
for i, (y, (f, b, lbl)) in enumerate(zip(layer_ys, layer_data)):
    box(ax, CX, y, 2.8, 0.7, f, b, lbl, fs=8.5)
    if i < len(layer_ys) - 1:
        arr(ax, CX, y + 0.35, CX, layer_ys[i+1] - 0.35)

# residual bypass
rx = CX - 1.6
ax.plot([rx, rx], [1.35, 3.25], color=SUB, lw=1.1)
ax.plot([rx, CX - 1.4], [1.35, 1.35], color=SUB, lw=1.1)
ax.annotate('', xy=(CX - 1.4, 3.25), xytext=(rx, 3.25),
            arrowprops=dict(arrowstyle='->', color=SUB, lw=1.1))
ax.text(rx - 0.1, 2.3, 'residual', ha='right', va='center',
        fontsize=7.5, color=SUB, rotation=90, style='italic')

box(ax, CX, 5.5, 2.8, 0.55, IO_F, IO_B, 'Output vectors', fs=8.5)
arr(ax, CX, 4.8 + 0.35, CX, 5.5 - 0.28)

fig.suptitle('Transformer — High-Level Structure', fontsize=12,
             fontweight='bold', color=LABEL, y=1.01)
plt.tight_layout()

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'transformer_overview.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved transformer_overview.png')
