import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, ax = plt.subplots(figsize=(13, 7))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 13)
ax.set_ylim(0, 7)
ax.axis('off')

LABEL = '#111111'
SUB   = '#374151'
DIM   = '#6b7280'
ARROW = '#9ca3af'
O_F   = '#f3f4f6'; O_B = '#6b7280'

# Head colours — 3 heads shown, each a distinct pastel
HEAD_COLS = [
    ('#dbeafe', '#2563eb'),   # blue
    ('#dcfce7', '#15803d'),   # green
    ('#fce7f3', '#9d174d'),   # pink
]
CONCAT_F = '#fef9c3'; CONCAT_B = '#ca8a04'
PROJ_F   = '#fef3c7'; PROJ_B   = '#b45309'

def box(cx, cy, w, h, fill, border, label, fs=8.5, bold=True):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle='round,pad=0.08',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold' if bold else 'normal',
            color=LABEL, zorder=4)

def arr(x1, y1, x2, y2, col=ARROW, lw=1.3):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw))

def line(x1, y1, x2, y2, col=ARROW, lw=1.2):
    ax.plot([x1, x2], [y1, y2], color=col, lw=lw, zorder=2)

# ── Layout ─────────────────────────────────────────────────────────────────────
N_HEADS  = 3
HEAD_YS  = [5.5, 3.5, 1.5]   # y centre for each head row
X_IN     = 1.0    # input label
X_PROJ   = 2.8    # W^Q W^K W^V projection boxes
X_HEAD   = 5.2    # attention head box
X_OUT_H  = 7.2    # head output vector
X_CONCAT = 9.2    # concat box
X_WO     = 11.0   # W^O projection
X_FINAL  = 12.5   # final output

BW_PROJ = 1.6; BH_PROJ = 0.52
BW_HEAD = 1.6; BH_HEAD = 0.62
BW_OUT  = 1.2; BH_OUT  = 0.48

# ── Input — single vertical line feeding all heads ─────────────────────────────
ax.text(X_IN, 6.6, 'Input  $X$\n(all tokens)', ha='center', fontsize=9,
        fontweight='bold', color=LABEL)
box(X_IN, 6.1, 1.4, 0.52, O_F, O_B, '$X$', fs=9)

# vertical trunk down
line(X_IN, 6.1 - 0.26, X_IN, HEAD_YS[-1], col=ARROW, lw=1.3)
# horizontal branches to each head
for hy in HEAD_YS:
    line(X_IN, hy, X_PROJ - BW_PROJ/2 - 0.05, hy, col=ARROW, lw=1.1)
    arr(X_IN, hy, X_PROJ - BW_PROJ/2 - 0.05, hy, col=ARROW, lw=1.1)

# ── Heads ──────────────────────────────────────────────────────────────────────
for i, (hy, (hf, hb)) in enumerate(zip(HEAD_YS, HEAD_COLS)):
    h_num = i + 1

    # Projection box
    box(X_PROJ, hy, BW_PROJ, BH_PROJ, hf, hb,
        f'$W^Q_{h_num},\\ W^K_{h_num},\\ W^V_{h_num}$', fs=8)
    arr(X_PROJ + BW_PROJ/2, hy, X_HEAD - BW_HEAD/2, hy, col=hb, lw=1.1)

    # Attention head box
    box(X_HEAD, hy, BW_HEAD, BH_HEAD, hf, hb,
        f'Attention\nHead {h_num}', fs=8.5)
    arr(X_HEAD + BW_HEAD/2, hy, X_OUT_H - BW_OUT/2, hy, col=hb, lw=1.1)

    # Head output
    box(X_OUT_H, hy, BW_OUT, BH_OUT, hf, hb, f'$z_{h_num}$', fs=9)

    # label on left
    ax.text(X_PROJ - BW_PROJ/2 - 0.12, hy, f'Head {h_num}',
            ha='right', va='center', fontsize=8.5, color=hb, fontweight='bold')

# ── Concat ─────────────────────────────────────────────────────────────────────
# lines from each head output to concat bracket
bx = X_CONCAT - 0.18
for hy in HEAD_YS:
    line(X_OUT_H + BW_OUT/2, hy, bx, hy, col=ARROW, lw=1.0)
line(bx, HEAD_YS[0], bx, HEAD_YS[-1], col=ARROW, lw=1.0)
arr(bx, HEAD_YS[1], X_CONCAT - 0.52, HEAD_YS[1], col=CONCAT_B, lw=1.3)

mid_y = HEAD_YS[1]
box(X_CONCAT, mid_y, 1.5, 0.65, CONCAT_F, CONCAT_B,
    'Concat\n$[z_1;\\ z_2;\\ z_3]$', fs=8.5)

# ── W^O projection ─────────────────────────────────────────────────────────────
arr(X_CONCAT + 0.75, mid_y, X_WO - 0.65, mid_y, col=PROJ_B, lw=1.3)
box(X_WO, mid_y, 1.2, 0.62, PROJ_F, PROJ_B, '$W^O$\nprojection', fs=8.5)

# ── Final output ───────────────────────────────────────────────────────────────
arr(X_WO + 0.6, mid_y, X_FINAL - 0.3, mid_y, col=ARROW, lw=1.3)
box(X_FINAL, mid_y, 0.55, 0.62, O_F, O_B, 'Out', fs=9)
ax.text(X_FINAL, mid_y - 0.55, 'back to\n$d_{\\mathrm{model}}$',
        ha='center', fontsize=7.5, color=DIM)

# ── Dimension annotations ──────────────────────────────────────────────────────
ax.text(X_HEAD, HEAD_YS[0] + 0.55, 'each head: $d_k = d_{\\mathrm{model}} / H$',
        ha='center', fontsize=8, color=DIM, style='italic')
ax.text(X_CONCAT, HEAD_YS[0] + 0.55, 'concat: $H \\times d_k$',
        ha='center', fontsize=8, color=DIM, style='italic')
ax.text(X_FINAL, HEAD_YS[0] + 0.55, '$d_{\\mathrm{model}}$',
        ha='center', fontsize=8, color=DIM, style='italic')

ax.set_title('Multi-Head Attention — $H$ parallel heads, concatenated and projected',
             fontsize=12, fontweight='bold', color=LABEL, pad=10)

# ── Legend ─────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=HEAD_COLS[0][0], edgecolor=HEAD_COLS[0][1],
                   label='Head 1 — learns one type of relationship'),
    mpatches.Patch(facecolor=HEAD_COLS[1][0], edgecolor=HEAD_COLS[1][1],
                   label='Head 2 — learns a different relationship'),
    mpatches.Patch(facecolor=HEAD_COLS[2][0], edgecolor=HEAD_COLS[2][1],
                   label='Head 3 — learns yet another relationship'),
    mpatches.Patch(facecolor=CONCAT_F, edgecolor=CONCAT_B,
                   label='Concatenated outputs — all heads combined'),
    mpatches.Patch(facecolor=PROJ_F, edgecolor=PROJ_B,
                   label='$W^O$ — projects back to $d_{\\mathrm{model}}$'),
]
fig.legend(handles=legend_items, loc='lower center', ncol=2, fontsize=9,
           framealpha=0.97, edgecolor='#d1d5db',
           bbox_to_anchor=(0.5, 0.0), bbox_transform=fig.transFigure,
           borderpad=0.7, labelspacing=0.45)

plt.subplots_adjust(bottom=0.16)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'multihead_attention.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved multihead_attention.png')
