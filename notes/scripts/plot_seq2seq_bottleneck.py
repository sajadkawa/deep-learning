import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, ax = plt.subplots(figsize=(13, 6.2))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 13)
ax.set_ylim(0, 6.2)
ax.axis('off')

LABEL = '#111111'
SUB = '#374151'
DIM = '#6b7280'
ARROW = '#9ca3af'

ENC_F = '#dbeafe'; ENC_B = '#2563eb'
CTX_F = '#fef3c7'; CTX_B = '#b45309'
DEC_F = '#dcfce7'; DEC_B = '#15803d'
BAD_F = '#fee2e2'; BAD_B = '#dc2626'
ATT_F = '#fef9c3'; ATT_B = '#ca8a04'


def box(cx, cy, w, h, fill, border, label, fs=8.5, bold=True):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.04',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold' if bold else 'normal',
            color=LABEL, zorder=4)


def arr(x1, y1, x2, y2, col=ARROW, lw=1.3, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw, linestyle=ls))


# Rows: 5 tokens, 50 tokens, 500 tokens, and Attention solution
rows = [
    (5.1, 'Short (5 tokens)', 3, ENC_F, ENC_B, CTX_F, CTX_B, 'manageable compression'),
    (3.9, 'Medium (50 tokens)', 5, ENC_F, ENC_B, CTX_F, CTX_B, 'early words fade'),
    (2.7, 'Long (500 tokens)', 7, ENC_F, ENC_B, BAD_F, BAD_B, 'severe information loss'),
]

for y, title, n_blocks, ef, eb, cf, cb, note in rows:
    ax.text(1.3, y, title, ha='center', va='center',
            fontsize=9, fontweight='bold', color=LABEL)
    start_x = 2.6
    step_w = min(0.62, 2.7 / n_blocks)
    gap = 0.14
    for i in range(n_blocks):
        cx = start_x + i * (step_w + gap) + step_w / 2
        lbl = f'$h_{i+1}$' if n_blocks <= 5 else ('...' if i == n_blocks - 2 else f'$h_{i+1}$' if i < n_blocks - 2 else '$h_T$')
        box(cx, y, step_w, 0.5, ef, eb, lbl, fs=7.5)
        if i > 0:
            prev_cx = start_x + (i - 1) * (step_w + gap) + step_w / 2
            arr(prev_cx + step_w / 2 + 0.04, y, cx - step_w / 2 - 0.04, y, col=eb, lw=1.0)
    last_x = start_x + (n_blocks - 1) * (step_w + gap) + step_w + 0.04

    cx_c = 7.1
    arr(last_x, y, cx_c - 0.54, y, col=cb, lw=1.5)
    box(cx_c, y, 1.0, 0.54, cf, cb, '$c \\in \\mathbb{R}^d$', fs=8.5)

    cx_d = 9.4
    arr(cx_c + 0.54, y, cx_d - 0.84, y, col=cb, lw=1.5)
    box(cx_d, y, 1.6, 0.52, DEC_F, DEC_B, 'Decoder', fs=8.5)
    ax.text(11.55, y, note, ha='center', va='center', fontsize=8,
            color=BAD_B if cb == BAD_B else SUB, style='italic')

# Divider above attention fix
ax.plot([0.3, 12.7], [1.95, 1.95], color='#d1d5db', lw=1.1, ls='--')

# Bottom row: Attention bypass (Note 27)
y_att = 0.95
ax.text(1.3, y_att, 'With Attention\n(Note 27)', ha='center', va='center',
        fontsize=9, fontweight='bold', color='#15803d')
hs = []
for i in range(5):
    cx = 2.85 + i * 0.72
    box(cx, y_att, 0.52, 0.48, ENC_F, ENC_B, f'$h_{i+1}$', fs=7.5)
    hs.append(cx)

box(7.1, y_att, 1.35, 0.54, ATT_F, ATT_B, 'Attention\nweights $\\alpha$', fs=8)
for i, cx in enumerate(hs):
    rad = -0.28 + i * 0.03
    ax.annotate('', xy=(7.1 - 0.45 + i * 0.14, y_att + 0.31), xytext=(cx, y_att + 0.28),
                arrowprops=dict(arrowstyle='->', color=ATT_B, lw=1.0, linestyle='--',
                                connectionstyle=f'arc3,rad={rad}'))

arr(7.1 + 0.72, y_att, 9.4 - 0.84, y_att, col=DEC_B, lw=1.5)
box(9.4, y_att, 1.6, 0.52, DEC_F, DEC_B, 'Decoder', fs=8.5)
ax.text(11.55, y_att, 'direct access to all states', ha='center', va='center',
        fontsize=8, color=DEC_B, fontweight='bold')

ax.set_title('The Seq2Seq Information Bottleneck — Fixed Context Vector vs Attention',
             fontsize=12, fontweight='bold', color=LABEL, pad=10)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'seq2seq_bottleneck.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved seq2seq_bottleneck.png')
