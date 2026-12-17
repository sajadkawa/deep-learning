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

CTRL_F = '#dbeafe'; CTRL_B = '#2563eb'
CONT_F = '#fef9c3'; CONT_B = '#ca8a04'
LOC_F = '#fef3c7'; LOC_B = '#b45309'
MEM_F = '#dcfce7'; MEM_B = '#15803d'
OUT_F = '#f3f4f6'; OUT_B = '#6b7280'


def box(cx, cy, w, h, fill, border, label, sub='', fs=8.5):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.07',
        facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3))
    ax.text(cx, cy + (0.13 if sub else 0), label, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=LABEL, zorder=4)
    if sub:
        ax.text(cx, cy - 0.19, sub, ha='center', va='center',
                fontsize=7.3, color=SUB, zorder=4)


def arr(x1, y1, x2, y2, col=ARROW, lw=1.3, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw, linestyle=ls))


# Controller on left
box(1.5, 3.2, 2.0, 1.3, CTRL_F, CTRL_B, 'Controller\n(LSTM / MLP)', 'emits $k_t, \\beta_t, g_t, s_t, \\gamma_t$', fs=9)

# Stage 1: Content-based addressing
box(4.4, 4.4, 2.4, 0.9, CONT_F, CONT_B, '1. Content Addressing', 'cosine($k_t, M_i$) with $\\beta_t$', fs=8.5)
arr(2.5, 3.55, 3.2, 4.4, col=CTRL_B)

# Stage 2: Interpolation gate
box(4.4, 2.6, 2.4, 0.9, LOC_F, LOC_B, '2. Interpolation ($g_t$)', 'blend content & prev $w_{t-1}$', fs=8.5)
arr(4.4, 3.95, 4.4, 3.05, col=CONT_B)
arr(2.5, 2.85, 3.2, 2.6, col=CTRL_B)

# Stage 3: Shift & sharpen
box(7.4, 2.6, 2.3, 0.9, LOC_F, LOC_B, '3. Shift & Sharpen', 'shift $s_t$ then power $\\gamma_t$', fs=8.5)
arr(5.6, 2.6, 6.25, 2.6, col=LOC_B)

# Final weights w_t
box(7.4, 4.4, 2.0, 0.8, OUT_F, OUT_B, 'Weights $w_t$', '$\\sum_i w_t(i) = 1$', fs=8.5)
arr(7.4, 3.05, 7.4, 4.0, col=LOC_B)

# Memory matrix M on right
box(10.8, 3.3, 2.6, 2.4, MEM_F, MEM_B, '', fs=9.5)
ax.text(10.8, 4.1, 'External Memory $M$', ha='center', va='center',
        fontsize=9.5, fontweight='bold', color=LABEL, zorder=4)
ax.text(10.8, 3.65, '$N$ slots × $d$ dims', ha='center', va='center',
        fontsize=8, color=SUB, zorder=4)
ax.plot([9.75, 11.85], [3.25, 3.25], color=MEM_B, lw=0.9, alpha=0.5, zorder=4)
ax.text(10.8, 2.65, 'Read: $r_t = \\sum_i w_t(i) M_i$\nWrite: erase & add',
        ha='center', va='center', fontsize=7.8, color=SUB, zorder=5)

arr(8.4, 4.4, 9.48, 3.7, col=MEM_B, lw=1.5)
# Feedback from memory read to controller
ax.plot([10.8, 10.8, 1.5, 1.5], [2.03, 1.1, 1.1, 2.55], color=MEM_B, lw=1.3, ls='--')
arr(1.5, 1.1, 1.5, 2.55, col=MEM_B, lw=1.3, ls='--')
ax.text(6.1, 0.82, 'Read vector $r_t$ feeds back to controller at next step',
        ha='center', va='center', fontsize=8, color=MEM_B, style='italic')

# Content lookup dashed arrow from Memory top to Stage 1 top (avoiding Weights box)
ax.annotate('', xy=(4.4, 4.92), xytext=(10.8, 4.57),
            arrowprops=dict(arrowstyle='->', color=CONT_B, lw=1.2, linestyle='dashed',
                            connectionstyle='arc3,rad=0.22'))
ax.text(7.55, 5.72, 'compare $k_t$ against memory slots', ha='center', fontsize=8, color=CONT_B)

ax.set_title('Neural Turing Machine — Content + Location Addressing Pipeline',
             fontsize=12, fontweight='bold', color=LABEL, pad=10)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'ntm_addressing.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved ntm_addressing.png')
