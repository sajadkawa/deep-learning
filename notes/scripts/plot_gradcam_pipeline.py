import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

fig, ax = plt.subplots(figsize=(13, 5.8))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.8)
ax.axis('off')

LABEL = '#111111'
SUB = '#374151'
ARROW = '#9ca3af'

F_F = '#dbeafe'; F_B = '#2563eb'
G_F = '#fce7f3'; G_B = '#9d174d'
A_F = '#fef3c7'; A_B = '#b45309'
H_F = '#dcfce7'; H_B = '#15803d'


def grid_box(cx, cy, vals, fill, border, title, fs=8):
    w, h = 1.45, 1.15
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.05',
        facecolor=fill, edgecolor=border, linewidth=1.4, zorder=3))
    ax.text(cx, cy + h / 2 + 0.2, title, ha='center', va='center',
            fontsize=8.2, fontweight='bold', color=LABEL)
    txt = f'{vals[0][0]:.2f}   {vals[0][1]:.2f}\n{vals[1][0]:.2f}   {vals[1][1]:.2f}'
    ax.text(cx, cy, txt, ha='center', va='center', fontsize=fs,
            color=LABEL, fontweight='bold', zorder=4)


def arr(x1, y1, x2, y2, col=ARROW):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=1.3))


ys = [4.4, 2.8, 1.2]
A_mats = [
    [[0.8, 0.2], [0.3, 0.6]],
    [[0.1, 0.9], [0.4, 0.5]],
    [[0.7, 0.3], [0.2, 0.8]],
]
alphas = [0.50, 0.30, 0.20]

ax.text(1.4, 5.4, '1. Final Conv Feature Maps $A^k$', ha='center', fontsize=9, fontweight='bold', color=F_B)
ax.text(4.3, 5.4, '2. Global-Avg Gradient $\\alpha^k$', ha='center', fontsize=9, fontweight='bold', color=G_B)
ax.text(7.2, 5.4, '3. Weighted Maps $\\alpha^k A^k$', ha='center', fontsize=9, fontweight='bold', color=A_B)
ax.text(10.8, 5.4, '4. Sum + ReLU Heatmap $L^c$', ha='center', fontsize=9, fontweight='bold', color=H_B)

for k, (y, mat, al) in enumerate(zip(ys, A_mats, alphas)):
    grid_box(1.4, y, mat, F_F, F_B, f'$A^{k+1}$')
    arr(2.18, y, 3.35, y)
    ax.add_patch(mpatches.FancyBboxPatch(
        (3.4, y - 0.35), 1.8, 0.7, boxstyle='round,pad=0.05',
        facecolor=G_F, edgecolor=G_B, linewidth=1.4, zorder=3))
    ax.text(4.3, y, f'$\\alpha^{k+1} = {al:.2f}$', ha='center', va='center',
            fontsize=9, fontweight='bold', color=LABEL, zorder=4)
    arr(5.25, y, 6.4, y)
    wmat = [[al * mat[0][0], al * mat[0][1]], [al * mat[1][0], al * mat[1][1]]]
    grid_box(7.2, y, wmat, A_F, A_B, f'$\\alpha^{k+1} A^{k+1}$')
    arr(8.0, y, 9.5, 2.8, col=H_B)

# Final Heatmap L^c
Lc = [[0.57, 0.43], [0.31, 0.61]]
ax.add_patch(mpatches.FancyBboxPatch(
    (9.55, 1.8), 2.5, 2.0, boxstyle='round,pad=0.07',
    facecolor=H_F, edgecolor=H_B, linewidth=1.8, zorder=3))
ax.text(10.8, 3.45, '$L^c = \\mathrm{ReLU}(\\sum_k \\alpha^k A^k)$', ha='center', va='center',
        fontsize=9, fontweight='bold', color=LABEL, zorder=4)
ax.text(10.8, 2.55, '0.57     0.43\n\n0.31     0.61', ha='center', va='center',
        fontsize=11, fontweight='bold', color=LABEL, zorder=4)
ax.text(10.8, 1.35, 'Highest saliency:\ntop-left (0.57) & bottom-right (0.61)',
        ha='center', va='center', fontsize=8, color=H_B, style='italic')

ax.set_title('Grad-CAM Pipeline — Worked Example ($K = 3$ Feature Maps)',
             fontsize=12, fontweight='bold', color=LABEL, pad=10)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'gradcam_pipeline.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved gradcam_pipeline.png')
