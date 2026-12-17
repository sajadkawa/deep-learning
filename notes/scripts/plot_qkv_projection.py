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
SUB   = '#374151'
ARROW = '#9ca3af'
EMB_F = '#f3f4f6'; EMB_B = '#6b7280'
Q_F   = '#dbeafe'; Q_B   = '#2563eb'
K_F   = '#fce7f3'; K_B   = '#9d174d'
V_F   = '#dcfce7'; V_B   = '#15803d'

def box(cx, cy, w, h, fill, border, label, fs=8.5):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle='round,pad=0.07',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=LABEL, zorder=4)

def arr(x1, y1, x2, y2, col=ARROW, lw=1.3):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw))

# ── Constants ──────────────────────────────────────────────────────────────────
TOKENS = ['"the"', '"cat"', '"sat"']
YS     = [4.2, 2.8, 1.4]   # one row per token, top to bottom

X_TOK  = 0.7    # token label
X_EMB  = 2.0    # embedding box
X_WQ   = 3.6    # W^Q box
X_WK   = 4.8    # W^K box
X_WV   = 6.0    # W^V box
X_Q    = 8.0    # q_i output
X_K    = 9.2    # k_i output
X_V    = 10.4   # v_i output

BW_EMB = 1.6;  BH = 0.52
BW_W   = 0.85; BH_W = 0.42
BW_OUT = 0.85

# ── Section headers ────────────────────────────────────────────────────────────
ax.text(2.0,  5.1, 'Token embedding', ha='center', fontsize=8.5, fontweight='bold', color=SUB)
ax.text(4.8,  5.1, 'Projection matrices\n(shared across all tokens)', ha='center', fontsize=8.5, fontweight='bold', color=SUB)
ax.text(9.2,  5.1, 'Output vectors\nper token', ha='center', fontsize=8.5, fontweight='bold', color=SUB)

ax.plot([7.1, 7.1], [0.5, 5.3], color='#d1d5db', lw=1.0, ls='--', zorder=1)

# ── W label headers ────────────────────────────────────────────────────────────
ax.text(X_WQ, 4.85, '$W^Q$', ha='center', fontsize=9, fontweight='bold', color=Q_B)
ax.text(X_WK, 4.85, '$W^K$', ha='center', fontsize=9, fontweight='bold', color=K_B)
ax.text(X_WV, 4.85, '$W^V$', ha='center', fontsize=9, fontweight='bold', color=V_B)
ax.text(X_Q,  4.85, '$q_i$', ha='center', fontsize=9, fontweight='bold', color=Q_B)
ax.text(X_K,  4.85, '$k_i$', ha='center', fontsize=9, fontweight='bold', color=K_B)
ax.text(X_V,  4.85, '$v_i$', ha='center', fontsize=9, fontweight='bold', color=V_B)

# ── Per-token rows ─────────────────────────────────────────────────────────────
for y, tok in zip(YS, TOKENS):
    # token label
    ax.text(X_TOK, y, tok, ha='center', va='center',
            fontsize=10, fontweight='bold', color=LABEL)
    # embedding box
    box(X_EMB, y, BW_EMB, BH, EMB_F, EMB_B, '$x_i$', fs=9)
    # arrow emb → W boxes
    arr(X_EMB + BW_EMB/2, y, X_WQ - BW_W/2, y, col=ARROW)
    # W^Q, W^K, W^V boxes (same for every row — shared weights)
    box(X_WQ, y, BW_W, BH_W, Q_F, Q_B, '$W^Q$', fs=8)
    box(X_WK, y, BW_W, BH_W, K_F, K_B, '$W^K$', fs=8)
    box(X_WV, y, BW_W, BH_W, V_F, V_B, '$W^V$', fs=8)
    # arrows W → output
    arr(X_WQ + BW_W/2 + 0.05, y, X_Q - BW_OUT/2 - 0.05, y, col=Q_B, lw=1.1)
    arr(X_WK + BW_W/2 + 0.05, y, X_K - BW_OUT/2 - 0.05, y, col=K_B, lw=1.1)
    arr(X_WV + BW_W/2 + 0.05, y, X_V - BW_OUT/2 - 0.05, y, col=V_B, lw=1.1)
    # output q, k, v boxes
    box(X_Q, y, BW_OUT, BH, Q_F, Q_B, '$q_i$', fs=9)
    box(X_K, y, BW_OUT, BH, K_F, K_B, '$k_i$', fs=9)
    box(X_V, y, BW_OUT, BH, V_F, V_B, '$v_i$', fs=9)

# ── Shared-weights brace on left of W column ──────────────────────────────────
bx = X_WQ - BW_W/2 - 0.12
ax.plot([bx, bx], [YS[-1] - 0.3, YS[0] + 0.3], color='#9ca3af', lw=1.2)
ax.plot([bx, X_WQ - BW_W/2], [YS[0]  + 0.3, YS[0]  + 0.3], color='#9ca3af', lw=1.2)
ax.plot([bx, X_WQ - BW_W/2], [YS[-1] - 0.3, YS[-1] - 0.3], color='#9ca3af', lw=1.2)
ax.text(bx - 0.08, (YS[0] + YS[-1]) / 2, 'same\nweights', ha='right', va='center',
        fontsize=7.5, color='#6b7280', style='italic')

# ── Bottom note ────────────────────────────────────────────────────────────────
ax.text(6.5, 0.55,
        '$q_i = x_i W^Q$       $k_i = x_i W^K$       $v_i = x_i W^V$',
        ha='center', fontsize=9.5, color=LABEL,
        bbox=dict(facecolor='#fef9c3', edgecolor='#ca8a04',
                  boxstyle='round,pad=0.35', linewidth=1.0))

ax.set_title('Token → Query, Key, Value Projection', fontsize=12,
             fontweight='bold', color=LABEL, pad=10)

# ── Legend ─────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=Q_F, edgecolor=Q_B, label='Query $q_i$ — what this token is looking for'),
    mpatches.Patch(facecolor=K_F, edgecolor=K_B, label='Key $k_i$ — what this token offers to others'),
    mpatches.Patch(facecolor=V_F, edgecolor=V_B, label='Value $v_i$ — what this token contributes if selected'),
]
fig.legend(handles=legend_items, loc='lower center', ncol=3, fontsize=9,
           framealpha=0.97, edgecolor='#d1d5db',
           bbox_to_anchor=(0.5, 0.0), bbox_transform=fig.transFigure,
           borderpad=0.7, labelspacing=0.45)

plt.subplots_adjust(bottom=0.14)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'qkv_projection.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved qkv_projection.png')
