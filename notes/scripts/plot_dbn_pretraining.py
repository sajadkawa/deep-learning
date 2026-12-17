import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, ax = plt.subplots(figsize=(13, 5.5))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.5)
ax.axis('off')

LABEL = '#111111'
SUB = '#374151'
ARROW = '#9ca3af'

IN_F = '#dbeafe'; IN_B = '#2563eb'
H_F = '#fef3c7'; H_B = '#b45309'
FRZ_F = '#f3f4f6'; FRZ_B = '#6b7280'
OUT_F = '#dcfce7'; OUT_B = '#15803d'


def box(cx, cy, w, h, fill, border, label, sub='', fs=8.5):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.06',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy + (0.11 if sub else 0), label, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=LABEL, zorder=4)
    if sub:
        ax.text(cx, cy - 0.19, sub, ha='center', va='center',
                fontsize=7.3, color=SUB, zorder=4)


def arr(x1, y1, x2, y2, col=ARROW, lw=1.3, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw, linestyle=ls))


# Stage 1: Train RBM1
x1 = 1.8
ax.text(x1, 4.9, 'Step 1: Train RBM$_1$', ha='center', fontsize=9.5, fontweight='bold', color=LABEL)
box(x1, 1.1, 2.0, 0.72, IN_F, IN_B, 'Raw Data $v$', 'unlabelled')
box(x1, 2.4, 2.0, 0.72, H_F, H_B, 'Hidden $h^{(1)}$', 'train $W^{(1)}$ via CD-1')
arr(x1, 1.48, x1, 2.02, col=IN_B)
ax.text(x1, 3.1, 'learns low-level\nfeatures', ha='center', fontsize=7.5, color=SUB, style='italic')

# Stage 2: Freeze RBM1, Train RBM2
x2 = 5.1
ax.text(x2, 4.9, 'Step 2: Train RBM$_2$', ha='center', fontsize=9.5, fontweight='bold', color=LABEL)
box(x2, 1.1, 2.0, 0.72, FRZ_F, FRZ_B, 'Raw Data $v$', 'input')
box(x2, 2.4, 2.0, 0.72, FRZ_F, FRZ_B, 'Hidden $h^{(1)}$', 'frozen $W^{(1)}$')
box(x2, 3.7, 2.0, 0.72, H_F, H_B, 'Hidden $h^{(2)}$', 'train $W^{(2)}$ via CD-1')
arr(x2, 1.48, x2, 2.02, col=FRZ_B)
arr(x2, 2.78, x2, 3.32, col=H_B)
ax.text(x2, 4.38, 'learns higher-level features', ha='center', fontsize=7.5, color=SUB, style='italic')

# Stage 3: Add classifier head + Supervised Fine-tuning
x3 = 8.6
ax.text(x3, 4.9, 'Step 3: Fine-Tune End-to-End', ha='center', fontsize=9.5, fontweight='bold', color='#15803d')
box(x3, 1.0, 2.2, 0.62, IN_F, IN_B, 'Labelled Data $(v, y)$')
box(x3, 2.1, 2.2, 0.65, H_F, H_B, 'Hidden $h^{(1)}$ ($W^{(1)}$)')
box(x3, 3.2, 2.2, 0.65, H_F, H_B, 'Hidden $h^{(2)}$ ($W^{(2)}$)')
box(x3, 4.3, 2.2, 0.65, OUT_F, OUT_B, 'Classifier Head $\\hat{y}$')
arr(x3, 1.33, x3, 1.76, col=ARROW)
arr(x3, 2.44, x3, 2.86, col=ARROW)
arr(x3, 3.54, x3, 3.96, col=ARROW)

# Backprop fine-tuning arrow down the right side
ax.annotate('', xy=(10.1, 1.0), xytext=(10.1, 4.3),
            arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.7, linestyle='--'))
ax.text(10.35, 2.65, 'backprop\nfine-tuning\n(all weights)', ha='left', va='center',
        fontsize=8.2, fontweight='bold', color='#dc2626')

# Horizontal stage arrows
arr(3.0, 2.4, 3.9, 2.4, col='#374151', lw=1.4)
arr(6.3, 2.4, 7.3, 2.4, col='#374151', lw=1.4)

ax.set_title('Deep Belief Network — Greedy Layer-Wise Pre-Training & Fine-Tuning',
             fontsize=12, fontweight='bold', color=LABEL, pad=10)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'dbn_pretraining.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved dbn_pretraining.png')
