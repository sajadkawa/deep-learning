import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# Positional encoding: show embeddings + PE vectors being added
# Then show the sinusoidal pattern as a colour grid

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor('white')

LABEL = '#111111'
SUB   = '#374151'
DIM   = '#6b7280'
ARROW = '#9ca3af'
EMB_F = '#f3f4f6'; EMB_B = '#6b7280'
PE_F  = '#dbeafe'; PE_B  = '#2563eb'
OUT_F = '#dcfce7'; OUT_B = '#15803d'

# ── Panel 1: addition diagram ──────────────────────────────────────────────────
ax = axes[0]
ax.set_facecolor('white')
ax.set_xlim(0, 7); ax.set_ylim(0, 6); ax.axis('off')
ax.set_title('Adding Positional Encoding to Embeddings', fontsize=10,
             fontweight='bold', color=LABEL, pad=8)

words  = ['"Thinking"', '"Machines"', '"are"']
emb_x  = 1.2
pe_x   = 3.0
out_x  = 5.2
ys     = [4.5, 3.0, 1.5]
BW = 1.5; BH = 0.6

for y, w in zip(ys, words):
    # word label
    ax.text(0.1, y, w, ha='left', va='center', fontsize=9,
            fontweight='bold', color=LABEL)
    # embedding box
    ax.add_patch(mpatches.FancyBboxPatch(
        (emb_x - BW/2, y - BH/2), BW, BH,
        boxstyle='round,pad=0.07',
        facecolor=EMB_F, edgecolor=EMB_B, linewidth=1.4, zorder=3))
    ax.text(emb_x, y, 'embedding\n$e_t$', ha='center', va='center',
            fontsize=8, fontweight='bold', color=LABEL, zorder=4)

    ax.text(2.1, y, '+', ha='center', va='center',
            fontsize=14, color=SUB, fontweight='bold')

    # PE box
    ax.add_patch(mpatches.FancyBboxPatch(
        (pe_x - BW/2, y - BH/2), BW, BH,
        boxstyle='round,pad=0.07',
        facecolor=PE_F, edgecolor=PE_B, linewidth=1.4, zorder=3))
    ax.text(pe_x, y, 'positional\nencoding PE($t$)', ha='center', va='center',
            fontsize=7.5, fontweight='bold', color=LABEL, zorder=4)

    ax.text(4.1, y, '=', ha='center', va='center',
            fontsize=14, color=SUB, fontweight='bold')

    # output box
    ax.add_patch(mpatches.FancyBboxPatch(
        (out_x - BW/2, y - BH/2), BW, BH,
        boxstyle='round,pad=0.07',
        facecolor=OUT_F, edgecolor=OUT_B, linewidth=1.4, zorder=3))
    ax.text(out_x, y, 'input to\nencoder', ha='center', va='center',
            fontsize=8, fontweight='bold', color=LABEL, zorder=4)

ax.text(3.5, 0.55,
        'input$_t$ = $e_t$ + PE($t$)',
        ha='center', fontsize=10, color=LABEL,
        bbox=dict(facecolor='#fef9c3', edgecolor='#ca8a04',
                  boxstyle='round,pad=0.35', linewidth=1.0))

# ── Panel 2: sinusoidal pattern heatmap ───────────────────────────────────────
import numpy as np
ax2 = axes[1]
ax2.set_facecolor('white')
ax2.set_title('Sinusoidal Positional Encoding Pattern\n(20 positions × 64 dimensions)',
              fontsize=10, fontweight='bold', color=LABEL, pad=8)

n_pos  = 20
d_model = 64
PE = np.zeros((n_pos, d_model))
for t in range(n_pos):
    for i in range(0, d_model, 2):
        PE[t, i]   = np.sin(t / (10000 ** (i / d_model)))
        PE[t, i+1] = np.cos(t / (10000 ** (i / d_model)))

im = ax2.imshow(PE, aspect='auto', cmap='RdBu', vmin=-1, vmax=1,
                origin='upper')
ax2.set_xlabel('Dimension index', fontsize=9, color=SUB)
ax2.set_ylabel('Position $t$', fontsize=9, color=SUB)
ax2.tick_params(labelsize=8)
plt.colorbar(im, ax=ax2, fraction=0.03, pad=0.04)
ax2.text(32, 21.5,
         'Left half: sine   Right half: cosine\nEach row = unique position fingerprint',
         ha='center', fontsize=8, color=SUB, style='italic')

plt.tight_layout()

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'positional_encoding.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved positional_encoding.png')
