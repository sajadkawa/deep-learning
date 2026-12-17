import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, ax = plt.subplots(figsize=(13, 6.2))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 13)
ax.set_ylim(-0.2, 6.2)
ax.axis('off')

LABEL = '#111111'
SUB = '#374151'
DIM = '#6b7280'
ARROW = '#9ca3af'

IN_F = '#f3f4f6'; IN_B = '#6b7280'
ENC_F = '#dbeafe'; ENC_B = '#2563eb'
CODE_F = '#fef3c7'; CODE_B = '#b45309'
SPARSE_F = '#fef9c3'; SPARSE_B = '#ca8a04'
NOISE_F = '#fee2e2'; NOISE_B = '#dc2626'
DEC_F = '#dcfce7'; DEC_B = '#15803d'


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


# Row 1: Undercomplete AE
y1 = 5.0
ax.text(1.15, y1, 'Undercomplete\nAE', ha='center', va='center', fontsize=9, fontweight='bold', color=LABEL)
box(3.1, y1, 1.3, 0.72, IN_F, IN_B, '$x$', '$d$ dims')
box(5.0, y1, 1.4, 0.65, ENC_F, ENC_B, 'Encoder', '$f_\\phi$')
box(6.9, y1, 1.0, 0.48, CODE_F, CODE_B, '$z$', '$k < d$')
box(8.8, y1, 1.4, 0.65, DEC_F, DEC_B, 'Decoder', '$g_\\theta$')
box(10.8, y1, 1.3, 0.72, IN_F, IN_B, '$\\hat{x}$', '$\\mathcal{L}(x, \\hat{x})$')
arr(3.75, y1, 4.3, y1); arr(5.7, y1, 6.4, y1); arr(7.4, y1, 8.1, y1); arr(9.5, y1, 10.15, y1)
ax.text(12.25, y1, 'narrow\nbottleneck', ha='center', va='center', fontsize=7.8, color=DIM, style='italic')

# Row 2: Sparse AE
y2 = 3.1
ax.text(1.15, y2, 'Sparse AE', ha='center', va='center', fontsize=9, fontweight='bold', color=LABEL)
box(3.1, y2, 1.3, 0.72, IN_F, IN_B, '$x$', '$d$ dims')
box(5.0, y2, 1.4, 0.65, ENC_F, ENC_B, 'Encoder', '$f_\\phi$')
box(6.9, y2, 1.5, 0.85, SPARSE_F, SPARSE_B, '$z$ (sparse)', '$k \\geq d,\\ \\lambda\\sum |z_j|$')
box(8.8, y2, 1.4, 0.65, DEC_F, DEC_B, 'Decoder', '$g_\\theta$')
box(10.8, y2, 1.3, 0.72, IN_F, IN_B, '$\\hat{x}$', '$\\mathcal{L} + \\lambda\\|z\\|_1$')
arr(3.75, y2, 4.3, y2); arr(5.7, y2, 6.15, y2); arr(7.65, y2, 8.1, y2); arr(9.5, y2, 10.15, y2)
ax.text(12.25, y2, 'most units\nnear zero', ha='center', va='center', fontsize=7.8, color=DIM, style='italic')

# Row 3: Denoising AE
y3 = 1.2
ax.text(1.15, y3, 'Denoising AE', ha='center', va='center', fontsize=9, fontweight='bold', color=LABEL)
box(2.5, y3, 1.0, 0.65, IN_F, IN_B, '$x$', 'clean')
box(4.1, y3, 1.2, 0.65, NOISE_F, NOISE_B, '$\\tilde{x}$', 'corrupted')
box(5.8, y3, 1.2, 0.65, ENC_F, ENC_B, 'Encoder', '$f_\\phi$')
box(7.4, y3, 1.0, 0.52, CODE_F, CODE_B, '$z$', 'code')
box(9.0, y3, 1.2, 0.65, DEC_F, DEC_B, 'Decoder', '$g_\\theta$')
box(10.8, y3, 1.4, 0.68, IN_F, IN_B, '$\\hat{x}$', '$\\mathcal{L}(x, \\hat{x})$')
arr(3.0, y3, 3.5, y3, col=NOISE_B)
arr(4.7, y3, 5.2, y3); arr(6.4, y3, 6.9, y3); arr(7.9, y3, 8.4, y3); arr(9.6, y3, 10.1, y3)
# Clean target arc from x to loss at x_hat
ax.annotate('', xy=(10.8, y3 - 0.36), xytext=(2.5, y3 - 0.34),
            arrowprops=dict(arrowstyle='->', color=DEC_B, lw=1.2, linestyle='--',
                            connectionstyle='arc3,rad=0.14'))
ax.text(6.65, 0.08, 'loss compares $\\hat{x}$ against clean target $x$',
        ha='center', va='center', fontsize=8, color=DEC_B, style='italic')

ax.set_title('Autoencoder Variants — Preventing the Identity Solution',
             fontsize=12, fontweight='bold', color=LABEL, pad=10)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'ae_variants.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved ae_variants.png')
