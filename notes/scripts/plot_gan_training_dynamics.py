import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
fig.patch.set_facecolor('white')

LABEL = '#111111'
SUB = '#374151'
DIM = '#6b7280'

# Panel 1: Alternating 2-step GAN training loop
ax = axes[0]
ax.set_facecolor('white')
ax.set_xlim(0, 6); ax.set_ylim(0, 5.5); ax.axis('off')
ax.set_title('Alternating GAN Training Loop', fontsize=11, fontweight='bold', color=LABEL, pad=8)


def box(cx, cy, w, h, fill, border, label, sub=''):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.07',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy + (0.14 if sub else 0), label, ha='center', va='center',
            fontsize=8.5, fontweight='bold', color=LABEL, zorder=4)
    if sub:
        ax.text(cx, cy - 0.22, sub, ha='center', va='center',
                fontsize=7.3, color=SUB, zorder=4)


# Step 1 box
box(3.0, 4.1, 4.8, 1.35, '#dbeafe', '#2563eb',
    'Step 1 — Update Discriminator ($\\phi$)',
    'Freeze $G_\\theta$. Train $D_\\phi$ to push $D(x_{\\mathrm{real}}) \\to 1$ and $D(G(z)) \\to 0$\nMinimise $\\mathcal{L}_D = -[\\log D(x) + \\log(1 - D(G(z)))]$')

# Step 2 box
box(3.0, 1.6, 4.8, 1.35, '#dcfce7', '#15803d',
    'Step 2 — Update Generator ($\\theta$)',
    'Freeze $D_\\phi$. Backprop through $D_\\phi(G_\\theta(z))$ to push $D(G(z)) \\to 1$\nMinimise $\\mathcal{L}_G = -\\log D(G(z))$')

# Loop arrows
ax.annotate('', xy=(5.65, 1.75), xytext=(5.65, 3.95),
            arrowprops=dict(arrowstyle='->', color='#374151', lw=1.5,
                            connectionstyle='arc3,rad=-0.28'))
ax.annotate('', xy=(0.35, 3.95), xytext=(0.35, 1.75),
            arrowprops=dict(arrowstyle='->', color='#374151', lw=1.5,
                            connectionstyle='arc3,rad=-0.28'))
ax.text(3.0, 0.45, 'Repeat until Nash equilibrium: $p_G = p_{\\mathrm{data}}$, $D(x) = 0.5$',
        ha='center', va='center', fontsize=8.3, color=SUB,
        bbox=dict(facecolor='#fef9c3', edgecolor='#ca8a04', boxstyle='round,pad=0.3'))

# Panel 2: Saturating vs Non-saturating Generator Loss
ax2 = axes[1]
ax2.set_facecolor('white')
p = np.linspace(0.02, 0.98, 200)
loss_sat = np.log(1.0 - p)
loss_nonsat = -np.log(p)

ax2.plot(p, loss_sat, color='#dc2626', lw=2.2, label='Original: $\\log(1 - D(G(z)))$ (saturates near $0$)')
ax2.plot(p, loss_nonsat, color='#15803d', lw=2.2, label='Non-saturating: $-\\log D(G(z))$ (steep near $0$)')
ax2.axvline(0.1, color='#9ca3af', ls='--', lw=1.0)
ax2.annotate('Early training:\n$D(G(z)) \\approx 0$\nsteep gradient here',
             xy=(0.08, -np.log(0.08)), xytext=(0.24, 2.7),
             arrowprops=dict(arrowstyle='->', color='#15803d', lw=1.2),
             fontsize=8, color='#15803d', fontweight='bold')
ax2.annotate('Flat slope near $0$\n(vanishing gradient)',
             xy=(0.1, np.log(0.9)), xytext=(0.24, -1.6),
             arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.2),
             fontsize=8, color='#dc2626', fontweight='bold')

ax2.axhline(0, color='#d1d5db', lw=0.8)
ax2.set_xlabel('$D(G(z))$ — Discriminator probability that fake is real', fontsize=9, color=SUB)
ax2.set_ylabel('Generator objective value', fontsize=9, color=SUB)
ax2.set_title('Saturating vs Non-Saturating Generator Loss', fontsize=11, fontweight='bold', color=LABEL, pad=8)
ax2.legend(loc='upper right', fontsize=8, frameon=True, edgecolor='#d1d5db')
ax2.grid(alpha=0.25)

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), '..', 'images', 'gan_training_dynamics.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved gan_training_dynamics.png')
