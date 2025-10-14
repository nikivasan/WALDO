import logging
import json
from pathlib import Path
from datetime import datetime
from geopy.distance import geodesic
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for SLURM
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points on Earth.
    Uses geopy's geodesic distance (more accurate than Haversine).
    
    Args:
        lat1, lon1: Latitude and longitude of point 1 (in decimal degrees)
        lat2, lon2: Latitude and longitude of point 2 (in decimal degrees)
    
    Returns:
        Distance in kilometers
    
    Example:
        >>> calculate_haversine_distance(40.7128, -74.0060, 34.0522, -118.2437)
        3944.42  # NYC to LA distance in km
    """
    return geodesic((lat1, lon1), (lat2, lon2)).kilometers


def setup_logging(output_dir):
    """
    Setup logging configuration for training.
    Creates both file and console handlers with appropriate formatting.
    
    Args:
        output_dir: Path object or string - directory where log file will be saved
    
    Returns:
        logger: Configured root logger
    
    Log files saved to: output_dir/training_YYYYMMDD_HHMMSS.log
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create timestamped log filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = output_dir / f"training_{timestamp}.log"
    
    # Configure root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Remove any existing handlers
    logger.handlers.clear()
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    simple_formatter = logging.Formatter(
        fmt='%(levelname)-8s | %(message)s'
    )
    
    # File handler (detailed format)
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    # Console handler (simple format for readability)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    logger.info(f"Logging initialized. Log file: {log_file}")
    logger.info("="*80)
    
    return logger


def save_config(args, filepath):
    """
    Save training configuration to a JSON file.
    Converts argparse.Namespace to dictionary and saves as formatted JSON.
    
    Args:
        args: argparse.Namespace or dict - training arguments/configuration
        filepath: Path object or string - where to save the config JSON
    
    Example config.json:
        {
            "model_name": "Qwen/Qwen2.5-VL-7B-Instruct",
            "learning_rate": 0.0002,
            "train_batch_size": 2,
            ...
        }
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert Namespace to dict if needed
    if hasattr(args, '__dict__'):
        config_dict = vars(args)
    else:
        config_dict = args
    
    # Convert Path objects to strings for JSON serialization
    config_dict_serializable = {}
    for key, value in config_dict.items():
        if isinstance(value, Path):
            config_dict_serializable[key] = str(value)
        else:
            config_dict_serializable[key] = value
    
    # Save as formatted JSON
    with open(filepath, 'w') as f:
        json.dump(config_dict_serializable, f, indent=2, sort_keys=True)
    
    logging.info(f"Configuration saved to: {filepath}")


def plot_training_metrics(model, output_dir):
    """
    Plot and save training metrics including loss curves and stratified accuracies.
    
    Args:
        model: Trained QwenGeolocationModel with recorded metrics
        output_dir: Directory to save plots
    """
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*80)
    logger.info("GENERATING TRAINING PLOTS")
    logger.info("="*80)
    
    # 1. Loss curves
    if model.training_losses and model.validation_losses:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        epochs = range(1, len(model.training_losses) + 1)
        
        ax.plot(epochs, model.training_losses, 'b-', label='Training Loss', linewidth=2)
        ax.plot(epochs, model.validation_losses, 'r-', label='Validation Loss', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        loss_plot_path = plots_dir / "loss_curves.png"
        plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved loss curves: {loss_plot_path}")
    
    # 2. Accuracy metrics over epochs
    if model.validation_metrics['continent_acc']:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        epochs = range(1, len(model.validation_metrics['continent_acc']) + 1)
        
        # Continent accuracy
        axes[0, 0].plot(epochs, model.validation_metrics['continent_acc'], 'g-', linewidth=2, marker='o')
        axes[0, 0].set_title('Continent Accuracy', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Accuracy', fontsize=11)
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Country accuracy
        axes[0, 1].plot(epochs, model.validation_metrics['country_acc'], 'b-', linewidth=2, marker='o')
        axes[0, 1].set_title('Country Accuracy', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Accuracy', fontsize=11)
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].grid(True, alpha=0.3)
        
        # State accuracy
        axes[1, 0].plot(epochs, model.validation_metrics['state_acc'], 'orange', linewidth=2, marker='o')
        axes[1, 0].set_title('State Accuracy', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch', fontsize=11)
        axes[1, 0].set_ylabel('Accuracy', fontsize=11)
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Town accuracy
        axes[1, 1].plot(epochs, model.validation_metrics['town_acc'], 'purple', linewidth=2, marker='o')
        axes[1, 1].set_title('Town Accuracy', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch', fontsize=11)
        axes[1, 1].set_ylabel('Accuracy', fontsize=11)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        acc_plot_path = plots_dir / "accuracy_curves.png"
        plt.savefig(acc_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved accuracy curves: {acc_plot_path}")
    
    # 3. Coordinate error over epochs
    if model.validation_metrics['coord_error_km']:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        epochs = range(1, len(model.validation_metrics['coord_error_km']) + 1)
        
        ax.plot(epochs, model.validation_metrics['coord_error_km'], 'r-', linewidth=2, marker='o')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Mean Error (km)', fontsize=12)
        ax.set_title('Coordinate Error Over Training', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        coord_plot_path = plots_dir / "coordinate_error.png"
        plt.savefig(coord_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved coordinate error plot: {coord_plot_path}")
    
    # 4. Summary metrics bar chart (final epoch)
    if model.validation_metrics['continent_acc']:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        metrics_names = ['Continent', 'Country', 'State', 'Town']
        metrics_values = [
            model.validation_metrics['continent_acc'][-1],
            model.validation_metrics['country_acc'][-1],
            model.validation_metrics['state_acc'][-1],
            model.validation_metrics['town_acc'][-1]
        ]
        
        colors = ['green', 'blue', 'orange', 'purple']
        bars = ax.bar(metrics_names, metrics_values, color=colors, alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.3f}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Final Validation Accuracies by Level', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')
        
        summary_plot_path = plots_dir / "final_accuracies.png"
        plt.savefig(summary_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved summary accuracies: {summary_plot_path}")
    
    # 5. Save metrics to CSV
    metrics_df = pd.DataFrame({
        'epoch': range(1, len(model.training_losses) + 1),
        'train_loss': model.training_losses,
        'val_loss': model.validation_losses,
        'continent_acc': model.validation_metrics['continent_acc'],
        'country_acc': model.validation_metrics['country_acc'],
        'state_acc': model.validation_metrics['state_acc'],
        'town_acc': model.validation_metrics['town_acc'],
        'coord_error_km': model.validation_metrics['coord_error_km']
    })
    
    csv_path = output_dir / "training_metrics.csv"
    metrics_df.to_csv(csv_path, index=False)
    logger.info(f"Saved metrics CSV: {csv_path}")
    
    logger.info("="*80 + "\n")