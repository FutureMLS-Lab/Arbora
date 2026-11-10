"""Shared style of the paper's data figures: fonts, sizes and one color per method."""
import matplotlib.pyplot as plt

# Column width of the ACL two-column format (219.1 TeX pt). Figures are saved at exactly this width and included with
# width=\columnwidth, so the font sizes below are the printed sizes.
COLUMN_WIDTH_IN = 3.03


def apply_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['TeX Gyre Heros', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'mathtext.fontset': 'stix',
        'font.size': 8,
        'axes.linewidth': 0.6,
        'axes.edgecolor': '#333333',
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.linestyle': '-',
        'grid.linewidth': 0.4,
        'grid.color': '#e6e6e6',
        'axes.titlesize': 8,
        'axes.labelsize': 8,
        'axes.labelpad': 2,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.pad': 2,
        'ytick.major.pad': 2,
        'legend.fontsize': 7.5,
        'legend.frameon': False,
        'legend.handlelength': 1.8,
        'legend.handletextpad': 0.5,
        'legend.columnspacing': 1.0,
        'legend.labelspacing': 0.3,
        'lines.linewidth': 1.2,
        'lines.markersize': 4,
        'figure.dpi': 110,
        'savefig.dpi': 300,
        'savefig.bbox': 'standard',   # keep the exact figure width; constrained layout sets the margins
        'pdf.fonttype': 42,           # embed TrueType fonts, not Type 3
    })


# Colorblind-safe palette (Okabe-Ito hues; purple from Paul Tol)
BLUE = '#0072B2'
SKY = '#56B4E9'
GREY = '#5F6368'
PURPLE = '#AA3377'
ORANGE = '#E69F00'

METHOD_COLORS = {
    'DFlash2': GREY,
    'DFlash2 + DDTree': ORANGE,
    'Arbora': BLUE,
    'Arbora w/o experts': SKY,
    'Arbora w/o path scorer': PURPLE,
}


def clean_spines(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
