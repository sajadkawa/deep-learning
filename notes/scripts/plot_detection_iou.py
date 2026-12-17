import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
fig.patch.set_facecolor('white')

LABEL = '#111111'
SUB = '#374151'
DIM = '#6b7280'
ARROW = '#9ca3af'

# Panel 1: Two-Stage vs One-Stage Detection Pipelines
ax = axes[0]
ax.set_facecolor('white')
ax.set_xlim(0, 7.2); ax.set_ylim(0, 5.5); ax.axis('off')
ax.set_title('Object Detection: Two-Stage vs One-Stage', fontsize=11, fontweight='bold', color=LABEL, pad=8)


def box(cx, cy, w, h, fill, border, label, fs=8):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.06',
        facecolor=fill, edgecolor=border, linewidth=1.4, zorder=3))
    ax.text(cx, cy, label, ha='center', va='center', fontsize=fs,
            fontweight='bold', color=LABEL, zorder=4)


def arr(x1, y1, x2, y2, col=ARROW):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=col, lw=1.3))


# Two-Stage (Faster R-CNN)
ax.text(3.5, 4.85, 'Two-Stage (Faster R-CNN) — higher accuracy', ha='center',
        fontsize=9, fontweight='bold', color='#2563eb')
xs2 = [0.85, 2.25, 3.7, 5.15, 6.45]
labs2 = ['Image', 'CNN\nBackbone', 'RPN +\nRoI Pool', 'Class &\nBox Head', 'Boxes']
cols2 = [('#f3f4f6', '#6b7280'), ('#dbeafe', '#2563eb'), ('#fef9c3', '#ca8a04'),
         ('#fef3c7', '#b45309'), ('#dcfce7', '#15803d')]
for i, (x, lbl, (f, b)) in enumerate(zip(xs2, labs2, cols2)):
    box(x, 3.85, 1.05, 0.72, f, b, lbl, fs=7.5)
    if i > 0:
        arr(xs2[i - 1] + 0.56, 3.85, x - 0.56, 3.85)

ax.plot([0.2, 6.8], [2.8, 2.8], color='#d1d5db', lw=1.0, ls='--')

# One-Stage (YOLO / SSD)
ax.text(3.5, 2.25, 'One-Stage (YOLO / SSD) — real-time single pass', ha='center',
        fontsize=9, fontweight='bold', color='#15803d')
xs1 = [1.0, 2.7, 4.5, 6.2]
labs1 = ['Image', 'CNN\nBackbone', 'S×S Grid\nHead', 'Boxes +\nClasses']
cols1 = [('#f3f4f6', '#6b7280'), ('#dbeafe', '#2563eb'), ('#fef3c7', '#b45309'),
         ('#dcfce7', '#15803d')]
for i, (x, lbl, (f, b)) in enumerate(zip(xs1, labs1, cols1)):
    box(x, 1.25, 1.2, 0.72, f, b, lbl, fs=7.5)
    if i > 0:
        arr(xs1[i - 1] + 0.64, 1.25, x - 0.64, 1.25)

# Panel 2: IoU Worked Example geometry
ax2 = axes[1]
ax2.set_facecolor('white')
ax2.set_xlim(0, 65); ax2.set_ylim(0, 60)
ax2.invert_yaxis()  # image coordinates: y increases downward
ax2.set_title('IoU Worked Example — Intersection over Union', fontsize=11, fontweight='bold', color=LABEL, pad=8)

# Predicted box: (10, 12) to (50, 48)
ax2.add_patch(mpatches.Rectangle((10, 12), 40, 36, facecolor='#dbeafe', alpha=0.45,
                                 edgecolor='#2563eb', lw=2.0, label='Predicted (10,12,50,48), area=1440'))
# Ground truth box: (15, 10) to (55, 45)
ax2.add_patch(mpatches.Rectangle((15, 10), 40, 35, facecolor='#dcfce7', alpha=0.45,
                                 edgecolor='#15803d', lw=2.0, label='Ground Truth (15,10,55,45), area=1400'))
# Intersection: (15, 12) to (50, 45)
ax2.add_patch(mpatches.Rectangle((15, 12), 35, 33, facecolor='#fef9c3', alpha=0.75,
                                 edgecolor='#ca8a04', lw=1.8, ls='--', hatch='//',
                                 label='Intersection (15,12,50,45), area=1155'))

ax2.text(32.5, 28.5, 'Intersection\n35 × 33 = 1155', ha='center', va='center',
         fontsize=9, fontweight='bold', color=LABEL,
         bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ca8a04', boxstyle='round,pad=0.3'))
ax2.text(32.5, 55, 'Union = 1440 + 1400 − 1155 = 1685     IoU = 1155 / 1685 = 0.686',
         ha='center', va='center', fontsize=8.5, fontweight='bold', color=LABEL,
         bbox=dict(facecolor='#fef9c3', edgecolor='#ca8a04', boxstyle='round,pad=0.3'))

ax2.set_xlabel('$x$ (pixels)', fontsize=9, color=SUB)
ax2.set_ylabel('$y$ (pixels)', fontsize=9, color=SUB)
ax2.legend(loc='upper right', fontsize=7.5, frameon=True, edgecolor='#d1d5db')
ax2.grid(alpha=0.2)

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), '..', 'images', 'detection_iou.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print('Saved detection_iou.png')
