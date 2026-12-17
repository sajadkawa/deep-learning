import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# Shows the 6 steps of self-attention for one word ("Thinking")
# attending to two words ("Thinking", "Machines")
# Following Alammar exactly: score, divide by sqrt(dk), softmax, multiply values, sum

fig, ax = plt.subplots(figsize=(14, 8))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 14)
ax.set_ylim(0, 8)
ax.axis('off')

LABEL = '#111111'
SUB   = '#374151'
DIM   = '#6b7280'
ARROW = '#9ca3af'
Q_F = '#dbeafe'; Q_B = '#2563eb'
K_F = '#fce7f3'; K_B = '#9d174d'
V_F = '#dcfce7'; V_B = '#15803d'
S_F = '#fef9c3'; S_B = '#ca8a04'
O_F = '#f3f4f6'; O_B = '#6b7280'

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

# ── Two words: "Thinking" (word 1) and "Machines" (word 2) ────────────────────
# We compute self-attention for "Thinking"
# Rows: word 1 (top), word 2 (bottom)
Y1 = 6.5   # "Thinking"
Y2 = 4.5   # "Machines"

# ── Step labels across the top ────────────────────────────────────────────────
steps = [
    (1.1,  'Step 1\nEmbeddings'),
    (3.0,  'Step 2\nQ, K, V vectors'),
    (5.5,  'Step 3\nScores  q·k'),
    (7.5,  'Step 4\nDivide by √dₖ\nthen Softmax'),
    (9.8,  'Step 5\nMultiply\nvalues'),
    (12.2, 'Step 6\nSum →\noutput'),
]
for x, lbl in steps:
    ax.text(x, 7.7, lbl, ha='center', va='center', fontsize=8,
            fontweight='bold', color=SUB)

# ── Word 1: "Thinking" ────────────────────────────────────────────────────────
# Embedding
box(1.1, Y1, 1.6, 0.55, O_F, O_B, 'x₁\n"Thinking"', fs=8)
# Q, K, V
box(3.0, Y1 + 0.45, 1.3, 0.42, Q_F, Q_B, 'q₁ = [1,0,2]', fs=7.5)
box(3.0, Y1,        1.3, 0.42, K_F, K_B, 'k₁ = [0,1,1]', fs=7.5)
box(3.0, Y1 - 0.45, 1.3, 0.42, V_F, V_B, 'v₁ = [1,2,3]', fs=7.5)
arr(1.1 + 0.8, Y1, 3.0 - 0.65, Y1)

# ── Word 2: "Machines" ────────────────────────────────────────────────────────
box(1.1, Y2, 1.6, 0.55, O_F, O_B, 'x₂\n"Machines"', fs=8)
box(3.0, Y2 + 0.45, 1.3, 0.42, Q_F, Q_B, 'q₂ = [2,3,1]', fs=7.5)
box(3.0, Y2,        1.3, 0.42, K_F, K_B, 'k₂ = [1,1,0]', fs=7.5)
box(3.0, Y2 - 0.45, 1.3, 0.42, V_F, V_B, 'v₂ = [0,1,0]', fs=7.5)
arr(1.1 + 0.8, Y2, 3.0 - 0.65, Y2)

# ── Step 3: Scores for q₁ against k₁ and k₂ ──────────────────────────────────
# score1 = q1·k1 = 1*0+0*1+2*1 = 2
# score2 = q1·k2 = 1*1+0*1+2*0 = 1
box(5.5, Y1, 1.1, 0.48, S_F, S_B, 'q₁·k₁ = 2', fs=8)
box(5.5, Y2, 1.1, 0.48, S_F, S_B, 'q₁·k₂ = 1', fs=8)
# q1 arrow to both scores
arr(3.0 + 0.65, Y1 + 0.45, 5.5 - 0.55, Y1, col=Q_B, lw=1.0)
arr(3.0 + 0.65, Y1,        5.5 - 0.55, Y1, col=K_B, lw=1.0)
arr(3.0 + 0.65, Y2,        5.5 - 0.55, Y2, col=K_B, lw=1.0)
ax.text(5.5, Y1 + 0.55, 'q₁ · k₁', ha='center', fontsize=7.5, color=DIM)
ax.text(5.5, Y2 + 0.55, 'q₁ · k₂', ha='center', fontsize=7.5, color=DIM)

# ── Step 4: Divide by √dₖ=√3≈1.73, then softmax ──────────────────────────────
# scaled: 2/1.73=1.15, 1/1.73=0.58
# softmax: e^1.15=3.16, e^0.58=1.79, sum=4.95 → 0.638, 0.362
box(7.5, Y1, 1.3, 0.48, S_F, S_B, '÷√3 → 1.15\nsoftmax → 0.64', fs=7.5)
box(7.5, Y2, 1.3, 0.48, S_F, S_B, '÷√3 → 0.58\nsoftmax → 0.36', fs=7.5)
arr(5.5 + 0.55, Y1, 7.5 - 0.65, Y1, col=S_B)
arr(5.5 + 0.55, Y2, 7.5 - 0.65, Y2, col=S_B)

# ── Step 5: Multiply each value by softmax weight ─────────────────────────────
# 0.64 * v1 = 0.64*[1,2,3] = [0.64, 1.28, 1.92]
# 0.36 * v2 = 0.36*[0,1,0] = [0.00, 0.36, 0.00]
box(9.8, Y1, 1.5, 0.48, V_F, V_B, '0.64×v₁\n=[0.64,1.28,1.92]', fs=7)
box(9.8, Y2, 1.5, 0.48, V_F, V_B, '0.36×v₂\n=[0.00,0.36,0.00]', fs=7)
arr(7.5 + 0.65, Y1, 9.8 - 0.75, Y1, col=V_B)
arr(7.5 + 0.65, Y2, 9.8 - 0.75, Y2, col=V_B)
# also connect value vectors to step 5
line(3.0 + 0.65, Y1 - 0.45, 9.8 - 0.75, Y1, col=V_B, lw=0.8)
line(3.0 + 0.65, Y2 - 0.45, 9.8 - 0.75, Y2, col=V_B, lw=0.8)

# ── Step 6: Sum → output ──────────────────────────────────────────────────────
# [0.64+0.00, 1.28+0.36, 1.92+0.00] = [0.64, 1.64, 1.92]
bx = 9.8 + 0.75
line(bx, Y1, 12.2 - 0.1, Y1, col=V_B, lw=1.0)
line(bx, Y2, 12.2 - 0.1, Y2, col=V_B, lw=1.0)
line(12.2 - 0.1, Y1, 12.2 - 0.1, Y2, col=V_B, lw=1.0)
mid_y = (Y1 + Y2) / 2
arr(12.2 - 0.1, mid_y, 12.2 + 0.05, mid_y, col=V_B, lw=1.3)
box(12.9, mid_y, 1.4, 0.65, O_F, O_B, 'z₁\n[0.64,1.64,1.92]', fs=7.5)
ax.text(12.9, mid_y - 0.6, 'output for\n"Thinking"',
        ha='center', fontsize=7.5, color=DIM)

# ── Bottom formula ─────────────────────────────────────────────────────────────
ax.text(7.0, 0.5,
        r'$z_i = \sum_j \mathrm{softmax}\!\left(\frac{q_i \cdot k_j}{\sqrt{d_k}}\right) v_j$',
        ha='center', fontsize=11, color=LABEL,
        bbox=dict(facecolor='#fef9c3', edgecolor='#ca8a04',
                  boxstyle='round,pad=0.4', linewidth=1.0))

ax.set_title('Self-Attention — 6 Steps for One Word ("Thinking" attending to "Thinking", "Machines")',
             fontsize=11, fontweight='bold', color=LABEL, pad=10)

legend_items = [
    mpatches.Patch(facecolor=Q_F, edgecolor=Q_B, label='Query q — what this word is looking for'),
    mpatches.Patch(facecolor=K_F, edgecolor=K_B, label='Key k — what each word offers'),
    mpatches.Patch(facecolor=V_F, edgecolor=V_B, label='Value v — what each word contributes'),
    mpatches.Patch(facecolor=S_F, edgecolor=S_B, label='Scores / softmax weights'),
]
fig.legend(handles=legend_items, loc='lower center', ncol=4, fontsize=9,
           framealpha=0.97, edgecolor='#d1d5db',
           bbox_to_anchor=(0.5, 0.0), bbox_transform=fig.transFigure,
           borderpad=0.7, labelspacing=0.45)

plt.subplots_adjust(bottom=0.12)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'attention_steps.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved attention_steps.png')
