import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({
    "svg.fonttype": "none",   # keep text editable
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Calibri", "Helvetica", "DejaVu Sans"],
    "font.size": 9, # 10,
    "axes.labelsize": 9, # 10,
    "xtick.labelsize": 7, # 8,
    "ytick.labelsize": 7, # 8,
    "legend.fontsize": 7, # 8,

    # Line and Marker Styles
    "lines.linewidth": 1.2,         # For 7-inch wide figures
    "lines.markersize": 4,          # Standardize marker size
    "axes.linewidth": 0.8,          # Thickness of the plot frame

    # Layout and Export
    "figure.constrained_layout.use": True, # Better than tight_layout
    "savefig.dpi": 300,                    # Minimum for raster (PNG/TIFF)
    "savefig.format": "svg",               # Default to vector format
    "savefig.bbox": "tight",               # Ensures nothing is cut off
    "axes.unicode_minus": False,           # Fixes hyphen issues in some fonts
})


def plot_loss(losses):

    plt.figure(figsize=(3, 2))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    # plt.title('Loss Curve')
    plt.show()


def plot_loss_all(total_losses, hidden_losses, obs_losses):

    plt.figure(figsize=(3, 2))
    plt.plot(total_losses, label='total')
    plt.plot(hidden_losses, label='hidden')
    plt.plot(obs_losses, label='obs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    # plt.title('Loss Curve')
    plt.show()


def plot_model_losses(model_losses, model_names, colors=None, show_se=True, se_style='band', ylim_min=0, ylim_max=50, figsize=(3, 2), epoch_boundaries=None, save_fig=False, save_path='model_losses.svg'):
    plt.figure(figsize=figsize)
    if colors is None:
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5']

    if se_style not in {'band', 'bar'}:
        raise ValueError("se_style must be 'band' or 'bar'")
    
    for i, seed_losses_list in enumerate(model_losses):
        # Convert to numpy array: shape [n_seeds, n_epochs]
        losses_array = np.array(seed_losses_list)
        
        # Compute mean and std across seeds
        mean_loss = losses_array.mean(axis=0)
        std_loss = losses_array.std(axis=0)
        n_seeds = losses_array.shape[0]
        sem_loss = std_loss / np.sqrt(n_seeds)  # Standard error of the mean
        
        # Plot mean
        epochs = np.arange(1, len(mean_loss) + 1)
        color = colors[i % len(colors)]
        plt.plot(epochs, mean_loss, label=model_names[i], color=color, linewidth=1.2)
        
        # Plot standard error as either a band or error bars.
        if show_se:
            if se_style == 'band':
                plt.fill_between(epochs, mean_loss - sem_loss, mean_loss + sem_loss,
                                color=color, alpha=0.2)
            else:
                plt.errorbar(epochs, mean_loss, yerr=sem_loss, color=color, fmt='none',
                             ecolor=color, elinewidth=1.0, capsize=2, alpha=0.9)
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    # plt.title('Training Loss Comparison', fontweight='bold', pad=15)
    plt.legend(frameon=True, loc='best', framealpha=0.9)
    plt.grid(True, alpha=0.5, linestyle='--')
    plt.ylim(ylim_min, ylim_max)

    # Optional vertical separators between curriculum regimes.
    if epoch_boundaries is not None:
        regime_line_kwargs = {'color': 'k', 'linestyle': '--', 'linewidth': 0.9, 'alpha': 0.5}
        for boundary in epoch_boundaries:
            # Place separator between consecutive epochs (boundary is cumulative epoch count).
            plt.axvline(boundary - 0.5, **regime_line_kwargs)
    
    # Remove top and right spines
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if save_fig:
        plt.savefig(save_path)
    plt.show()


def plot_preds_all(preds_list, labels, colors=None, figsize=(3, 2), save_fig=False, save_path='position_preds.svg'):

    plt.figure(figsize=figsize)
    if colors is None:
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5']

    for i, preds in enumerate(preds_list):
        plt.plot(preds, label=labels[i], color=colors[i % len(colors)], linewidth=1.2, alpha=0.7)
    plt.xlabel('Time')
    plt.ylabel('Position')
    plt.legend()
    # plt.title('Loss Curve')

    plt.legend(frameon=True, loc='best', framealpha=0.9)
    plt.grid(True, alpha=0.5, linestyle='--')
    # plt.ylim(ylim_min, ylim_max)

    # Remove top and right spines
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    if save_fig:
        plt.savefig(save_path)
    plt.show()
