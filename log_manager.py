#!/usr/bin/env python3
"""
Loss Log Manager for DeblurLLGAN Training

This script provides utilities to manage, view, and analyze training loss logs.
"""

import os
import json
import csv
import argparse
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import glob

class LossLogManager:
    def __init__(self, experiment_name, log_dir=None):
        """
        Initialize the log manager
        
        Args:
            experiment_name (str): Name of the experiment
            log_dir (str): Custom log directory (optional)
        """
        self.experiment_name = experiment_name
        
        # Determine log directory
        if log_dir:
            self.log_dir = log_dir
        else:
            # Default to checkpoints directory
            self.log_dir = os.path.join('./checkpoints', experiment_name, 'logs')
        
        self.log_files = self._find_log_files()
    
    def _find_log_files(self):
        """Find all log files in the log directory"""
        if not os.path.exists(self.log_dir):
            print(f"Log directory not found: {self.log_dir}")
            return {}
        
        log_files = {
            'txt': os.path.join(self.log_dir, 'loss_log.txt'),
            'csv': glob.glob(os.path.join(self.log_dir, 'loss_log_*.csv')),
            'json': glob.glob(os.path.join(self.log_dir, 'loss_log_*.json')),
            'summary': os.path.join(self.log_dir, 'training_summary.json')
        }
        
        return log_files
    
    def list_logs(self):
        """List all available log files"""
        print(f"Log directory: {self.log_dir}")
        print("\nAvailable log files:")
        
        for log_type, files in self.log_files.items():
            if isinstance(files, list):
                if files:
                    print(f"\n{log_type.upper()} logs:")
                    for f in sorted(files):
                        print(f"  - {os.path.basename(f)}")
                else:
                    print(f"\n{log_type.upper()} logs: None found")
            else:
                if os.path.exists(files):
                    print(f"\n{log_type.upper()} log: {os.path.basename(files)}")
                else:
                    print(f"\n{log_type.upper()} log: Not found")
    
    def view_text_log(self, lines=50):
        """View the text log file"""
        txt_file = self.log_files['txt']
        if not os.path.exists(txt_file):
            print(f"Text log file not found: {txt_file}")
            return
        
        print(f"Last {lines} lines of text log:")
        print("=" * 50)
        
        with open(txt_file, 'r') as f:
            all_lines = f.readlines()
            for line in all_lines[-lines:]:
                print(line.rstrip())
    
    def load_csv_log(self, csv_file=None):
        """Load CSV log data into a pandas DataFrame"""
        if csv_file is None:
            if not self.log_files['csv']:
                print("No CSV log files found")
                return None
            csv_file = sorted(self.log_files['csv'])[-1]  # Use most recent
        
        if not os.path.exists(csv_file):
            print(f"CSV log file not found: {csv_file}")
            return None
        
        try:
            df = pd.read_csv(csv_file)
            print(f"Loaded CSV log: {os.path.basename(csv_file)}")
            print(f"Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading CSV file: {e}")
            return None
    
    def plot_losses(self, csv_file=None, save_plot=True):
        """Plot loss curves from CSV data"""
        df = self.load_csv_log(csv_file)
        if df is None:
            return
        
        # Get loss columns (exclude metadata columns)
        loss_columns = [col for col in df.columns if col not in ['timestamp', 'epoch', 'iteration', 'time_per_iter']]
        
        if not loss_columns:
            print("No loss columns found in CSV data")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training Losses - {self.experiment_name}', fontsize=16)
        
        # Plot 1: All losses over iterations
        ax1 = axes[0, 0]
        for col in loss_columns:
            ax1.plot(df['iteration'], df[col], label=col, alpha=0.8)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Loss')
        ax1.set_title('All Losses vs Iteration')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: All losses over epochs
        ax2 = axes[0, 1]
        for col in loss_columns:
            ax2.plot(df['epoch'], df[col], label=col, alpha=0.8)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title('All Losses vs Epoch')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Time per iteration
        ax3 = axes[1, 0]
        ax3.plot(df['iteration'], df['time_per_iter'], 'b-', alpha=0.7)
        ax3.set_xlabel('Iteration')
        ax3.set_ylabel('Time per Iteration (s)')
        ax3.set_title('Training Speed')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Loss statistics
        ax4 = axes[1, 1]
        loss_stats = df[loss_columns].describe()
        loss_stats.loc['final'] = df[loss_columns].iloc[-1]
        loss_stats.loc['min'] = df[loss_columns].min()
        loss_stats.loc['max'] = df[loss_columns].max()
        
        # Create a simple bar chart of final losses
        final_losses = df[loss_columns].iloc[-1]
        ax4.bar(range(len(final_losses)), final_losses.values)
        ax4.set_xticks(range(len(final_losses)))
        ax4.set_xticklabels(final_losses.index, rotation=45, ha='right')
        ax4.set_ylabel('Final Loss Value')
        ax4.set_title('Final Loss Values')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plot_file = os.path.join(self.log_dir, f'loss_plot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"Loss plot saved to: {plot_file}")
        
        plt.show()
    
    def export_summary(self, output_file=None):
        """Export a summary of the training"""
        if output_file is None:
            output_file = os.path.join(self.log_dir, f'training_summary_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        
        df = self.load_csv_log()
        if df is None:
            return
        
        with open(output_file, 'w') as f:
            f.write(f"Training Summary for {self.experiment_name}\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Training Duration: {len(df)} iterations\n")
            f.write(f"Total Epochs: {df['epoch'].max():.1f}\n")
            f.write(f"Average Time per Iteration: {df['time_per_iter'].mean():.3f} seconds\n")
            f.write(f"Total Training Time: {df['time_per_iter'].sum():.1f} seconds\n\n")
            
            # Loss statistics
            loss_columns = [col for col in df.columns if col not in ['timestamp', 'epoch', 'iteration', 'time_per_iter']]
            f.write("Loss Statistics:\n")
            f.write("-" * 20 + "\n")
            
            for col in loss_columns:
                f.write(f"\n{col}:\n")
                f.write(f"  Final: {df[col].iloc[-1]:.6f}\n")
                f.write(f"  Min: {df[col].min():.6f}\n")
                f.write(f"  Max: {df[col].max():.6f}\n")
                f.write(f"  Mean: {df[col].mean():.6f}\n")
                f.write(f"  Std: {df[col].std():.6f}\n")
        
        print(f"Training summary exported to: {output_file}")
    
    def compare_experiments(self, other_experiment_names):
        """Compare multiple experiments"""
        experiments = [self.experiment_name] + other_experiment_names
        all_data = {}
        
        for exp_name in experiments:
            # Create a temporary manager for each experiment
            temp_manager = LossLogManager(exp_name, self.log_dir.replace(self.experiment_name, exp_name))
            df = temp_manager.load_csv_log()
            if df is not None:
                all_data[exp_name] = df
        
        if len(all_data) < 2:
            print("Need at least 2 experiments with valid data for comparison")
            return
        
        # Plot comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Experiment Comparison', fontsize=16)
        
        # Get common loss columns
        all_loss_columns = set()
        for df in all_data.values():
            loss_columns = [col for col in df.columns if col not in ['timestamp', 'epoch', 'iteration', 'time_per_iter']]
            all_loss_columns.update(loss_columns)
        
        common_losses = list(all_loss_columns)
        
        # Plot 1: Final loss comparison
        ax1 = axes[0, 0]
        final_losses = {}
        for exp_name, df in all_data.items():
            loss_columns = [col for col in df.columns if col not in ['timestamp', 'epoch', 'iteration', 'time_per_iter']]
            final_losses[exp_name] = df[loss_columns].iloc[-1]
        
        # Create comparison plot
        x = range(len(common_losses))
        width = 0.8 / len(all_data)
        
        for i, (exp_name, final_loss) in enumerate(final_losses.items()):
            values = [final_loss.get(loss, 0) for loss in common_losses]
            ax1.bar([xi + i * width for xi in x], values, width, label=exp_name, alpha=0.8)
        
        ax1.set_xlabel('Loss Type')
        ax1.set_ylabel('Final Loss Value')
        ax1.set_title('Final Loss Comparison')
        ax1.set_xticks([xi + width * (len(all_data) - 1) / 2 for xi in x])
        ax1.set_xticklabels(common_losses, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Training time comparison
        ax2 = axes[0, 1]
        training_times = [df['time_per_iter'].sum() for df in all_data.values()]
        ax2.bar(all_data.keys(), training_times, alpha=0.8)
        ax2.set_ylabel('Total Training Time (s)')
        ax2.set_title('Training Time Comparison')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Convergence comparison (first loss type)
        ax3 = axes[1, 0]
        if common_losses:
            first_loss = common_losses[0]
            for exp_name, df in all_data.items():
                if first_loss in df.columns:
                    ax3.plot(df['iteration'], df[first_loss], label=exp_name, alpha=0.8)
            ax3.set_xlabel('Iteration')
            ax3.set_ylabel(f'{first_loss}')
            ax3.set_title(f'{first_loss} Convergence')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Iteration count comparison
        ax4 = axes[1, 1]
        iteration_counts = [len(df) for df in all_data.values()]
        ax4.bar(all_data.keys(), iteration_counts, alpha=0.8)
        ax4.set_ylabel('Total Iterations')
        ax4.set_title('Training Length Comparison')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save comparison plot
        plot_file = os.path.join(self.log_dir, f'experiment_comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {plot_file}")
        
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Loss Log Manager for DeblurLLGAN')
    parser.add_argument('experiment_name', help='Name of the experiment')
    parser.add_argument('--log_dir', help='Custom log directory')
    parser.add_argument('--action', choices=['list', 'view', 'plot', 'export', 'compare'], 
                       default='list', help='Action to perform')
    parser.add_argument('--lines', type=int, default=50, help='Number of lines to view (for view action)')
    parser.add_argument('--csv_file', help='Specific CSV file to use')
    parser.add_argument('--output', help='Output file for export')
    parser.add_argument('--compare_with', nargs='+', help='Other experiment names to compare with')
    
    args = parser.parse_args()
    
    manager = LossLogManager(args.experiment_name, args.log_dir)
    
    if args.action == 'list':
        manager.list_logs()
    elif args.action == 'view':
        manager.view_text_log(args.lines)
    elif args.action == 'plot':
        manager.plot_losses(args.csv_file)
    elif args.action == 'export':
        manager.export_summary(args.output)
    elif args.action == 'compare':
        if not args.compare_with:
            print("Please provide experiment names to compare with using --compare_with")
            return
        manager.compare_experiments(args.compare_with)

if __name__ == '__main__':
    main() 