"""
Common Plotting Utilities for DLOM Visualizations
===================================================
Provides reusable styling, color schemes, and helper functions
for all paper figures.

Paper Reference: All figures/charts in the paper
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for batch generation
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os
from config.params import OUTPUT_DIR, FIGURE_DPI, FIGURE_SIZE, RANDOM_SEED


# Consistent color palette across all figures
COLORS = {
    'elevator': '#2196F3',      # Blue — space elevator
    'rocket': '#FF5722',         # Orange/Red — traditional rocket
    'hybrid': '#4CAF50',         # Green — hybrid scheme
    'pareto_front': '#9C27B0',   # Purple — Pareto front
    'elbow_point': '#F44336',    # Red — optimal α=8.71% elbow point
    'risk_pdf': '#607D8B',       # Blue-grey — probability density
    'var_line': '#FF9800',       # Orange — VaR threshold
    'sensitivity': '#00BCD4',    # Cyan — sensitivity curves
    'grid_traditional': '#795548',  # Brown — traditional grid
    'grid_clean': '#8BC34A',     # Light green — clean energy
    'bar_scheme_a': '#90CAF9',   # Light blue bar
    'bar_scheme_b': '#FFAB91',   # Light orange bar
    'bar_scheme_c': '#A5D6A7',   # Light green bar
}

# Seaborn-style aesthetic
plt.rcParams.update({
    'figure.dpi': FIGURE_DPI,
    'savefig.dpi': FIGURE_DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})


def ensure_output_dir() -> str:
    """Create output directory if it doesn't exist and return its path."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


def save_figure(fig: plt.Figure, filename: str) -> str:
    """
    Save a matplotlib figure to the output directory.

    Args:
        fig: Matplotlib Figure object.
        filename: Output filename (e.g., 'fig1_pareto_front.png').

    Returns:
        Full path to the saved file.
    """
    ensure_output_dir()
    filepath = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Saved] {filepath}")
    return filepath


def format_trillions(x, pos=None) -> str:
    """Format large dollar amounts in trillions."""
    if x >= 1e12:
        return f'${x/1e12:.1f}T'
    elif x >= 1e9:
        return f'${x/1e9:.1f}B'
    elif x >= 1e6:
        return f'${x/1e6:.1f}M'
    else:
        return f'${x:.0f}'


def format_gigatons(x, pos=None) -> str:
    """Format emission amounts in Gt."""
    return f'{x:.3f} Gt'


def set_publication_style(ax: plt.Axes) -> None:
    """
    Apply consistent publication-quality styling to an axis.

    Args:
        ax: Matplotlib Axes object.
    """
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)
    ax.tick_params(width=0.5, length=4)
