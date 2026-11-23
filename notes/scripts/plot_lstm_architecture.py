import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# Taller figure — extra space at bottom for legend
fig, ax = plt.subplots(figsize=(13, 9))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 13)
ax.set_ylim(0.3, 7)
ax.axis('off')

# ── Colours ───────────────────────────────────────────────────────────────────
GF = {'f': '#fce7f3', 'i': '#dbeafe', 'c': '#fef3c7', 'o': '#dcfce7'}
GB = {'f': '#9d174d', 'i': '#1d4ed8', 'c': '#b45309', 'o': '#15803d'}
HWY   = '#374151'
HARR  = '#9ca3af'
BLUE  = '#2563eb'
GREEN = '#15803d'
LABEL = '#111111'
SUB   = '#374151'

# ── Geometry ──────────────────────────────────────────────────────────────────
HWY_Y  = 5.4
GATE_Y = 3.2
HID_Y  = 1.3
XT_Y   = 0.45

XF = 2.5
XI = 4.5
XC = 6.5
XO = 9.0

MUL_F_X = XF
ADD_X   = 7.5

GW, GH = 1.1, 0.7
NR = 0.24


def gate_box(cx, key, label, sub):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - GW/2, GATE_Y - GH/2), GW, GH,
        boxstyle='round,pad=0.06',
        facecolor=GF[key], edgecolor=GB[key], linewidth=1.5, zorder=4))
    ax.text(cx, GATE_Y + 0.12, label, ha='center', va='center',
            fontsize=9.5, fontweight='bold', color=LABEL, zorder=5)
    ax.text(cx, GATE_Y - 0.2, sub, ha='center', va='center',
            fontsize=7.5, color=SUB, zorder=5)


def node(cx, cy, fill, border, label, fs=11):
    ax.add_patch(plt.Circle((cx, cy), NR, facecolor=fill,
                             edgecolor=border, linewidth=1.4, zorder=4))
    ax.text(cx, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=LABEL, zorder=5)


def small_box(cx, cy, w, h, fill, border, label, fs=8.5):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle='round,pad=0.05',
        facecolor=fill, edgecolor=border, linewidth=1.3, zorder=4))
    ax.text(cx, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=LABEL, zorder=5)


def arr(x1, y1, x2, y2, col=HARR, lw=1.4):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw))


def line(x1, y1, x2, y2, col=HARR, lw=1.4, ls='-'):
    ax.plot([x1, x2], [y1, y2], color=col, lw=lw, linestyle=ls, zorder=2)


# ═══════════════════════════════════════════════════════════════════════════════
# CELL STATE HIGHWAY
# ═══════════════════════════════════════════════════════════════════════════════
arr(0.3, HWY_Y, MUL_F_X - NR, HWY_Y, col=HWY, lw=2.2)
line(MUL_F_X + NR, HWY_Y, ADD_X - NR, HWY_Y, col=HWY, lw=2.2)
arr(ADD_X + NR, HWY_Y, 11.5, HWY_Y, col=HWY, lw=2.2)

ax.text(0.15, HWY_Y + 0.28, r'$c_{t-1}$', fontsize=9.5,
        color=HWY, fontweight='bold', ha='left')
ax.text(11.55, HWY_Y + 0.28, r'$c_t$', fontsize=9.5,
        color=HWY, fontweight='bold', ha='left')

node(MUL_F_X, HWY_Y, GF['f'], GB['f'], '×', fs=12)
node(ADD_X, HWY_Y, '#fef9c3', '#ca8a04', '+', fs=13)

# ═══════════════════════════════════════════════════════════════════════════════
# GATE BOXES
# ═══════════════════════════════════════════════════════════════════════════════
gate_box(XF, 'f', 'σ', 'forget  $f_t$')
gate_box(XI, 'i', 'σ', 'input  $i_t$')
gate_box(XC, 'c', 'tanh', 'candidate  $\\tilde{c}_t$')
gate_box(XO, 'o', 'σ', 'output  $o_t$')

# ═══════════════════════════════════════════════════════════════════════════════
# FORGET GATE → × ON HIGHWAY
# ═══════════════════════════════════════════════════════════════════════════════
arr(XF, GATE_Y + GH/2, XF, HWY_Y - NR, col=GB['f'], lw=1.4)

# ═══════════════════════════════════════════════════════════════════════════════
# INPUT GATE × CANDIDATE → + ON HIGHWAY
# Multiply node sits directly below the + node so the final arrow is vertical.
# ═══════════════════════════════════════════════════════════════════════════════
MUL_IC_X = ADD_X          # same x as the + node
MUL_IC_Y = GATE_Y + 1.2

node(MUL_IC_X, MUL_IC_Y, '#fef9c3', '#ca8a04', '×', fs=12)

# input gate: go straight up to MUL_IC_Y, then right to MUL_IC_X
line(XI, GATE_Y + GH/2, XI, MUL_IC_Y, col=GB['i'], lw=1.4)
arr(XI, MUL_IC_Y, MUL_IC_X - NR, MUL_IC_Y, col=GB['i'], lw=1.4)

# candidate gate: go straight up to MUL_IC_Y, then left to MUL_IC_X
line(XC, GATE_Y + GH/2, XC, MUL_IC_Y, col=GB['c'], lw=1.4)
arr(XC, MUL_IC_Y, MUL_IC_X + NR, MUL_IC_Y, col=GB['c'], lw=1.4)

# multiply node → + node: straight vertical
arr(MUL_IC_X, MUL_IC_Y + NR, ADD_X, HWY_Y - NR, col=HARR, lw=1.4)

# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT GATE PATH: c_t → tanh → × ← o_t  →  h_t
# ═══════════════════════════════════════════════════════════════════════════════
TANH_X    = 10.8
TANH_Y    = GATE_Y + 1.2
MUL_OUT_X = 10.8
MUL_OUT_Y = TANH_Y - 1.0

small_box(TANH_X, TANH_Y, 0.9, 0.55, '#f3f4f6', '#9ca3af', 'tanh', fs=8.5)

# c_t taps down from highway at TANH_X
line(TANH_X, HWY_Y, TANH_X, TANH_Y + 0.28, col=HWY, lw=1.8)
arr(TANH_X, TANH_Y + 0.29, TANH_X, TANH_Y + 0.28, col=HWY, lw=1.8)

# tanh → multiply node (straight down)
arr(TANH_X, TANH_Y - 0.28, MUL_OUT_X, MUL_OUT_Y + NR, col=HARR, lw=1.4)

# multiply node
node(MUL_OUT_X, MUL_OUT_Y, GF['o'], GB['o'], '×', fs=12)

# output gate → multiply node: up from gate top, then right to node
arr(XO, GATE_Y + GH/2, XO, MUL_OUT_Y, col=GB['o'], lw=1.4)
arr(XO + NR, MUL_OUT_Y, MUL_OUT_X - NR, MUL_OUT_Y, col=GB['o'], lw=1.4)

# h_t drops straight down from multiply node
arr(MUL_OUT_X, MUL_OUT_Y - NR, MUL_OUT_X, HID_Y + NR, col=GREEN, lw=1.8)
ax.text(MUL_OUT_X + 0.25, (MUL_OUT_Y - NR + HID_Y + NR) / 2,
        r'$h_t$', fontsize=9.5, color=GREEN, fontweight='bold')

node(MUL_OUT_X, HID_Y, GF['o'], GB['o'], r'$h_t$', fs=8)

# h_t exits right — mirrors h_{t-1} entering from left
arr(MUL_OUT_X + NR, HID_Y, 12.5, HID_Y, col=GREEN, lw=1.8)
ax.text(12.55, HID_Y + 0.28, r'$h_t$', fontsize=9.5,
        color=GREEN, fontweight='bold', ha='left')
ax.text(12.55, HID_Y - 0.05, '(output + next\nhidden state)', fontsize=7,
        color=GREEN, ha='left', va='top')

# ═══════════════════════════════════════════════════════════════════════════════
# INPUT BUS: h_{t-1} and x_t feed all four gates
# ═══════════════════════════════════════════════════════════════════════════════

# h_{t-1} solid bus — ends at XO + GW/2, no extension beyond
arr(0.3, HID_Y, XF - GW/2 - 0.05, HID_Y, col=HWY, lw=1.8)
line(XF - GW/2 - 0.05, HID_Y, XO + GW/2, HID_Y, col=HWY, lw=1.6)
ax.text(0.15, HID_Y + 0.28, r'$h_{t-1}$', fontsize=9.5,
        color=HWY, fontweight='bold', ha='left')

for gx in [XF, XI, XC, XO]:
    arr(gx, HID_Y, gx, GATE_Y - GH/2, col=HWY, lw=1.3)

# x_t bus
arr(0.3, XT_Y, XO + GW/2, XT_Y, col=BLUE, lw=1.6)
ax.text(0.15, XT_Y + 0.22, r'$x_t$', fontsize=9.5,
        color=BLUE, fontweight='bold', ha='left')

for gx in [XF, XI, XC, XO]:
    line(gx, XT_Y, gx, HID_Y - NR - 0.05, col=BLUE, lw=1.1, ls='dotted')

# ═══════════════════════════════════════════════════════════════════════════════
# TITLE
# ═══════════════════════════════════════════════════════════════════════════════
ax.text(6.5, 6.75, 'LSTM Cell', ha='center', va='center',
        fontsize=12, fontweight='bold', color=LABEL)

# ═══════════════════════════════════════════════════════════════════════════════
# LEGEND — placed below the axes, no overlap
# ═══════════════════════════════════════════════════════════════════════════════
legend_items = [
    mpatches.Patch(facecolor=GF['f'], edgecolor=GB['f'],
                   label=r'Forget gate   $f_t = \sigma(W_f h_{t-1} + U_f x_t + b_f)$'),
    mpatches.Patch(facecolor=GF['i'], edgecolor=GB['i'],
                   label=r'Input gate    $i_t = \sigma(W_i h_{t-1} + U_i x_t + b_i)$'),
    mpatches.Patch(facecolor=GF['c'], edgecolor=GB['c'],
                   label=r'Candidate     $\tilde{c}_t = \tanh(W_c h_{t-1} + U_c x_t + b_c)$'),
    mpatches.Patch(facecolor=GF['o'], edgecolor=GB['o'],
                   label=r'Output gate   $o_t = \sigma(W_o h_{t-1} + U_o x_t + b_o)$'),
    mpatches.Patch(facecolor='white', edgecolor=HWY,
                   label=r'Cell state    $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$'),
    mpatches.Patch(facecolor='white', edgecolor=GREEN,
                   label=r'Hidden state  $h_t = o_t \odot \tanh(c_t)$'),
    mpatches.Patch(facecolor='#fce7f3', edgecolor='#9d174d',
                   label=r'$\times$  element-wise multiplication ($\odot$)'),
    mpatches.Patch(facecolor='#fef9c3', edgecolor='#ca8a04',
                   label=r'$+$  element-wise addition'),
]

fig.legend(handles=legend_items,
           loc='lower center',
           ncol=2,
           fontsize=10,
           framealpha=0.97,
           edgecolor='#d1d5db',
           bbox_to_anchor=(0.5, 0.01),
           bbox_transform=fig.transFigure,
           handlelength=1.5,
           handleheight=1.2,
           borderpad=0.8,
           labelspacing=0.6)

plt.subplots_adjust(bottom=0.26)

out = os.path.join(os.path.dirname(__file__), '..', 'images', 'lstm_architecture.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved lstm_architecture.png')
