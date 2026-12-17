import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
fig.patch.set_facecolor('white')

LABEL = '#111111'
SUB = '#374151'
VIS_F = '#dbeafe'; VIS_B = '#2563eb'
HID_F = '#fef3c7'; HID_B = '#b45309'
INTRA_C = '#dc2626'
CROSS_C = '#9ca3af'

v_ys = [1.0, 2.0, 3.0, 4.0]
h_ys = [1.5, 2.5, 3.5]
vx, hx = 1.6, 4.4


def draw_panel(ax, title, subtitle, intra=False):
    ax.set_facecolor('white')
    ax.set_xlim(0, 6)
    ax.set_ylim(0.1, 5.0)
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold', color=LABEL, pad=8)

    # Cross-layer edges (visible <-> hidden)
    for vy in v_ys:
        for hy in h_ys:
            ax.plot([vx, hx], [vy, hy], color=CROSS_C, lw=1.1, zorder=1)

    # Intra-layer edges (only in Full BM)
    if intra:
        for i in range(len(v_ys)):
            for j in range(i + 1, len(v_ys)):
                rad = 0.35 + 0.12 * (j - i - 1)
                ax.annotate('', xy=(vx, v_ys[j]), xytext=(vx, v_ys[i]),
                            arrowprops=dict(arrowstyle='-', color=INTRA_C, lw=1.3,
                                            linestyle='--', connectionstyle=f'arc3,rad=-{rad}'), zorder=2)
        for i in range(len(h_ys)):
            for j in range(i + 1, len(h_ys)):
                rad = 0.35 + 0.12 * (j - i - 1)
                ax.annotate('', xy=(hx, h_ys[j]), xytext=(hx, h_ys[i]),
                            arrowprops=dict(arrowstyle='-', color=INTRA_C, lw=1.3,
                                            linestyle='--', connectionstyle=f'arc3,rad={rad}'), zorder=2)

    for i, vy in enumerate(v_ys):
        ax.add_patch(plt.Circle((vx, vy), 0.3, facecolor=VIS_F, edgecolor=VIS_B, lw=1.6, zorder=3))
        ax.text(vx, vy, f'$v_{i+1}$', ha='center', va='center', fontsize=9, fontweight='bold', color=LABEL, zorder=4)

    for j, hy in enumerate(h_ys):
        ax.add_patch(plt.Circle((hx, hy), 0.3, facecolor=HID_F, edgecolor=HID_B, lw=1.6, zorder=3))
        ax.text(hx, hy, f'$h_{j+1}$', ha='center', va='center', fontsize=9, fontweight='bold', color=LABEL, zorder=4)

    ax.text(vx, 0.42, 'Visible units $v$', ha='center', fontsize=9, fontweight='bold', color=VIS_B)
    ax.text(hx, 0.42, 'Hidden units $h$', ha='center', fontsize=9, fontweight='bold', color=HID_B)
    ax.text(3.0, 4.72, subtitle, ha='center', fontsize=8.5,
            color=INTRA_C if intra else '#15803d', style='italic')


draw_panel(axes[0], 'Full Boltzmann Machine',
           'Intra-layer links ($v$-$v$, $h$-$h$) make sampling slow', intra=True)
draw_panel(axes[1], 'Restricted Boltzmann Machine (RBM)',
           'Bipartite only — units conditionally independent', intra=False)

legend_items = [
    mpatches.Patch(facecolor=VIS_F, edgecolor=VIS_B, label='Visible units $v$ (observed data)'),
    mpatches.Patch(facecolor=HID_F, edgecolor=HID_B, label='Hidden units $h$ (latent features)'),
    plt.Line2D([0], [0], color=CROSS_C, lw=1.5, label='Visible–hidden weights $w_{ij}$'),
    plt.Line2D([0], [0], color=INTRA_C, lw=1.5, ls='--', label='Intra-layer connections (removed in RBM)'),
]
fig.legend(handles=legend_items, loc='lower center', ncol=2, fontsize=8.5,
           framealpha=0.97, edgecolor='#d1d5db',
           bbox_to_anchor=(0.5, 0.0), bbox_transform=fig.transFigure, borderpad=0.6)

plt.tight_layout(rect=[0, 0.11, 1, 0.98])
out = os.path.join(os.path.dirname(__file__), '..', 'images', 'bm_vs_rbm.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved bm_vs_rbm.png')
