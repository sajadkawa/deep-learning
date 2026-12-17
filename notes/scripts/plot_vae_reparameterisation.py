import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, axes = plt.subplots(2, 1, figsize=(12, 6.2))
fig.patch.set_facecolor('white')

LABEL = '#111111'
SUB = '#374151'
ARROW = '#9ca3af'
ENC_F = '#dbeafe'; ENC_B = '#2563eb'
PAR_F = '#fef3c7'; PAR_B = '#b45309'
STO_F = '#fee2e2'; STO_B = '#dc2626'
EPS_F = '#f3f4f6'; EPS_B = '#6b7280'
DEC_F = '#dcfce7'; DEC_B = '#15803d'
GRAD_C = '#dc2626'
OK_C = '#15803d'


def box(ax, cx, cy, w, h, fill, border, label, sub='', fs=8.5):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.06',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy + (0.11 if sub else 0), label, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=LABEL, zorder=4)
    if sub:
        ax.text(cx, cy - 0.18, sub, ha='center', va='center',
                fontsize=7.3, color=SUB, zorder=4)


def arr(ax, x1, y1, x2, y2, col=ARROW, lw=1.4, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw, linestyle=ls))


# Panel 1: Naive sampling (gradient blocked)
ax = axes[0]
ax.set_facecolor('white')
ax.set_xlim(0, 12); ax.set_ylim(0, 3.0); ax.axis('off')
ax.set_title('Without Reparameterisation — Stochastic Node Blocks Backpropagation',
             fontsize=10.5, fontweight='bold', color=LABEL, pad=6)

box(ax, 1.3, 1.7, 1.4, 0.75, ENC_F, ENC_B, 'Encoder', '$f_\\phi(x)$')
box(ax, 3.6, 2.2, 1.4, 0.55, PAR_F, PAR_B, '$\\mu$')
box(ax, 3.6, 1.2, 1.4, 0.55, PAR_F, PAR_B, '$\\sigma$')
box(ax, 6.2, 1.7, 1.9, 0.8, STO_F, STO_B, 'Sample $z$', '$\\sim \\mathcal{N}(\\mu, \\sigma^2)$')
box(ax, 8.9, 1.7, 1.5, 0.75, DEC_F, DEC_B, 'Decoder', '$g_\\theta(z)$')
box(ax, 11.0, 1.7, 1.1, 0.65, PAR_F, PAR_B, 'Loss $\\mathcal{L}$')

arr(ax, 2.0, 1.9, 2.9, 2.2); arr(ax, 2.0, 1.5, 2.9, 1.2)
arr(ax, 4.3, 2.2, 5.25, 1.85); arr(ax, 4.3, 1.2, 5.25, 1.55)
arr(ax, 7.15, 1.7, 8.15, 1.7); arr(ax, 9.65, 1.7, 10.45, 1.7)

# Blocked gradient line below
arr(ax, 11.0, 1.25, 7.2, 0.65, col=GRAD_C, lw=1.5, ls='--')
ax.text(6.2, 0.62, '×  gradient blocked!', ha='center', va='center',
        fontsize=9, fontweight='bold', color=GRAD_C)
ax.text(8.9, 0.55, 'backprop path', ha='center', va='center', fontsize=7.5, color=GRAD_C, style='italic')

# Panel 2: Reparameterisation trick
ax = axes[1]
ax.set_facecolor('white')
ax.set_xlim(0, 12); ax.set_ylim(0, 3.2); ax.axis('off')
ax.set_title('With Reparameterisation Trick — Deterministic Path Through $\\mu$ and $\\sigma$',
             fontsize=10.5, fontweight='bold', color=LABEL, pad=6)

box(ax, 1.3, 1.8, 1.4, 0.75, ENC_F, ENC_B, 'Encoder', '$f_\\phi(x)$')
box(ax, 3.6, 2.35, 1.4, 0.55, PAR_F, PAR_B, '$\\mu$')
box(ax, 3.6, 1.25, 1.4, 0.55, PAR_F, PAR_B, '$\\sigma$')
box(ax, 6.2, 1.8, 2.1, 0.8, DEC_F, DEC_B, '$z = \\mu + \\sigma \\odot \\varepsilon$', 'deterministic in $\\mu, \\sigma$')
box(ax, 6.2, 0.5, 1.9, 0.55, EPS_F, EPS_B, '$\\varepsilon \\sim \\mathcal{N}(0, I)$', 'external noise')
box(ax, 9.0, 1.8, 1.5, 0.75, DEC_F, DEC_B, 'Decoder', '$g_\\theta(z)$')
box(ax, 11.0, 1.8, 1.1, 0.65, PAR_F, PAR_B, 'Loss $\\mathcal{L}$')

arr(ax, 2.0, 2.0, 2.9, 2.35); arr(ax, 2.0, 1.6, 2.9, 1.25)
arr(ax, 4.3, 2.35, 5.15, 1.95); arr(ax, 4.3, 1.25, 5.15, 1.65)
arr(ax, 6.2, 0.78, 6.2, 1.38, col=EPS_B, ls='--')
arr(ax, 7.25, 1.8, 8.25, 1.8); arr(ax, 9.75, 1.8, 10.45, 1.8)

# Flowing gradient path above
ax.annotate('', xy=(1.3, 2.92), xytext=(11.0, 2.92),
            arrowprops=dict(arrowstyle='->', color=OK_C, lw=1.6, linestyle='--'))
ax.plot([11.0, 11.0], [2.15, 2.92], color=OK_C, lw=1.4, ls='--')
ax.plot([3.6, 3.6], [2.64, 2.92], color=OK_C, lw=1.2, ls='--')
ax.text(6.15, 3.05, 'gradients flow cleanly back to $\\mu$, $\\sigma$, and encoder weights $\\phi$',
        ha='center', va='center', fontsize=8.3, fontweight='bold', color=OK_C)

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), '..', 'images', 'vae_reparameterisation.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved vae_reparameterisation.png')
