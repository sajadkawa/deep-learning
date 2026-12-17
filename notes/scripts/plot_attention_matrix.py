import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# Matrix form of self-attention: X -> Q,K,V -> softmax(QK^T/sqrt(dk))V
# Following Alammar: show X matrix, three W matrices, resulting Q K V,
# then the compact formula diagram

fig, ax = plt.subplots(figsize=(13, 6))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 13)
ax.set_ylim(0, 6)
ax.axis('off')

LABEL = '#111111'
SUB   = '#374151'
DIM   = '#6b7280'
ARROW = '#9ca3af'
X_F  = '#f3f4f6'; X_B  = '#6b7280'
Q_F  = '#dbeafe'; Q_B  = '#2563eb'
K_F  = '#fce7f3'; K_B  = '#9d174d'
V_F  = '#dcfce7'; V_B  = '#15803d'
W_F  = '#fef9c3'; W_B  = '#ca8a04'
O_F  = '#fef3c7'; O_B  = '#b45309'

def matrix_box(ax, cx, cy, w, h, fill, border, label, sublabel='', fs=9):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle='round,pad=0.08',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy + (0.12 if sublabel else 0), label,
            ha='center', va='center', fontsize=fs,
            fontweight='bold', color=LABEL, zorder=4)
    if sublabel:
        ax.text(cx, cy - 0.22, sublabel, ha='center', va='center',
                fontsize=7.5, color=DIM, zorder=4)

def arr(x1, y1, x2, y2, col=ARROW, lw=1.3):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw))

def mul(ax, cx, cy, fs=12):
    ax.text(cx, cy, '×', ha='center', va='center',
            fontsize=fs, color=SUB, fontweight='bold', zorder=4)

# ── Top row: X × W^Q = Q,  X × W^K = K,  X × W^V = V ─────────────────────────
Y_TOP = 4.5

# X matrix (n × d_model)
matrix_box(ax, 1.0, Y_TOP, 1.2, 1.1, X_F, X_B, 'X', 'n × d_model')
mul(ax, 1.85, Y_TOP)
matrix_box(ax, 2.7, Y_TOP, 1.0, 0.9, W_F, W_B, '$W^Q$', 'd_model × d_k')
ax.text(3.45, Y_TOP, '=', ha='center', va='center', fontsize=13, color=SUB, fontweight='bold')
matrix_box(ax, 4.2, Y_TOP, 1.0, 0.9, Q_F, Q_B, 'Q', 'n × d_k')

mul(ax, 5.1, Y_TOP)
matrix_box(ax, 5.9, Y_TOP, 1.0, 0.9, W_F, W_B, '$W^K$', 'd_model × d_k')
ax.text(6.65, Y_TOP, '=', ha='center', va='center', fontsize=13, color=SUB, fontweight='bold')
matrix_box(ax, 7.4, Y_TOP, 1.0, 0.9, K_F, K_B, 'K', 'n × d_k')

mul(ax, 8.3, Y_TOP)
matrix_box(ax, 9.1, Y_TOP, 1.0, 0.9, W_F, W_B, '$W^V$', 'd_model × d_v')
ax.text(9.85, Y_TOP, '=', ha='center', va='center', fontsize=13, color=SUB, fontweight='bold')
matrix_box(ax, 10.6, Y_TOP, 1.0, 0.9, V_F, V_B, 'V', 'n × d_v')

ax.text(6.5, 5.6, 'Step 1 — Pack embeddings into X, multiply by weight matrices to get Q, K, V',
        ha='center', fontsize=9, color=SUB, fontweight='bold')

# ── Divider ────────────────────────────────────────────────────────────────────
ax.plot([0.3, 12.7], [3.4, 3.4], color='#d1d5db', lw=1.0, ls='--')

# ── Bottom row: compact formula ────────────────────────────────────────────────
Y_BOT = 2.0

ax.text(6.5, 3.1, 'Step 2 — Compute all attention outputs in one matrix operation',
        ha='center', fontsize=9, color=SUB, fontweight='bold')

# softmax( Q K^T / sqrt(dk) )
matrix_box(ax, 1.5, Y_BOT, 1.0, 0.9, Q_F, Q_B, 'Q', 'n × d_k')
ax.text(2.2, Y_BOT, '·', ha='center', va='center', fontsize=16, color=SUB)
matrix_box(ax, 2.9, Y_BOT, 1.0, 0.9, K_F, K_B, '$K^T$', 'd_k × n')
ax.text(3.6, Y_BOT, '/', ha='center', va='center', fontsize=14, color=SUB)
ax.text(4.15, Y_BOT + 0.05, '$\\sqrt{d_k}$', ha='center', va='center', fontsize=10, color=SUB)
ax.text(4.7, Y_BOT, '→', ha='center', va='center', fontsize=13, color=ARROW)

# score matrix n×n
matrix_box(ax, 5.5, Y_BOT, 1.1, 0.9, W_F, W_B, 'Scores', 'n × n')
ax.text(6.25, Y_BOT, '→', ha='center', va='center', fontsize=13, color=ARROW)
ax.text(6.25, Y_BOT - 0.45, 'softmax\n(row-wise)', ha='center', fontsize=7.5, color=DIM)

# attention weights n×n
matrix_box(ax, 7.1, Y_BOT, 1.2, 0.9, W_F, W_B, 'Weights\n$\\alpha$', 'n × n')
ax.text(7.85, Y_BOT, '·', ha='center', va='center', fontsize=16, color=SUB)

# V
matrix_box(ax, 8.6, Y_BOT, 1.0, 0.9, V_F, V_B, 'V', 'n × d_v')
ax.text(9.3, Y_BOT, '=', ha='center', va='center', fontsize=13, color=SUB, fontweight='bold')

# output Z
matrix_box(ax, 10.2, Y_BOT, 1.1, 0.9, O_F, O_B, 'Z', 'n × d_v')
ax.text(10.2, Y_BOT - 0.65, 'one output\nvector per word', ha='center', fontsize=7.5, color=DIM)

# ── Compact formula box ────────────────────────────────────────────────────────
ax.text(6.5, 0.55,
        r'$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\dfrac{QK^T}{\sqrt{d_k}}\right)V$',
        ha='center', fontsize=11, color=LABEL,
        bbox=dict(facecolor='#fef9c3', edgecolor='#ca8a04',
                  boxstyle='round,pad=0.4', linewidth=1.0))

ax.set_title('Self-Attention — Matrix Form', fontsize=12,
             fontweight='bold', color=LABEL, pad=10)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'attention_matrix.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved attention_matrix.png')
