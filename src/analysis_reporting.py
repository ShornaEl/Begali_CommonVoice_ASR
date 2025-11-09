#!/usr/bin/env python3
"""
Step 11: Analysis and Reporting
Summarize training and validation results.
Compare performance at different curriculum stages.
Visualize WER/CER vs. difficulty level trends.
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import yaml
from datetime import datetime

class CurriculumAnalysis:
    """Analyze curriculum learning results"""
    
    def __init__(self, config_path="config.yaml", results_dir="./checkpoints"):
        """Initialize analysis"""
        # If config_path is relative, look for it in the project root
        config_file = Path(config_path)
        if not config_file.is_absolute():
            # Look in parent directory (project root)
            project_root = Path(__file__).parent.parent
            config_file = project_root / config_path
        with open(config_file, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup paths (relative to project root)
        project_root = Path(__file__).parent.parent
        results_dir_path = Path(results_dir)
        if not results_dir_path.is_absolute():
            self.results_dir = project_root / results_dir_path
        else:
            self.results_dir = results_dir_path
        
        output_dir_path = Path("./analysis_results")
        if not output_dir_path.is_absolute():
            self.output_dir = project_root / output_dir_path
        else:
            self.output_dir = output_dir_path
        self.output_dir.mkdir(exist_ok=True)
        
        # Set style for plots
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except:
            try:
                plt.style.use('seaborn-darkgrid')
            except:
                plt.style.use('default')
        sns.set_palette("husl")
    
    def load_training_results(self):
        """Load training results from all stages"""
        progress_file = self.results_dir / "training_progress.json"
        
        if not progress_file.exists():
            print(f"Training progress file not found: {progress_file}")
            return None
        
        with open(progress_file, 'r') as f:
            results = json.load(f)
        
        return results
    
    def load_evaluation_results(self):
        """Load evaluation results"""
        eval_file = self.results_dir / "evaluation_results.json"
        
        if not eval_file.exists():
            print(f"Evaluation results file not found: {eval_file}")
            return None
        
        with open(eval_file, 'r') as f:
            results = json.load(f)
        
        return results
    
    def plot_training_curves(self, results):
        """Plot training curves across stages"""
        if not results:
            return
        
        stages = [r['stage'] for r in results]
        train_losses = [r.get('eval_results', {}).get('train_loss', 0) for r in results]
        eval_losses = [r.get('eval_results', {}).get('eval_loss', 0) for r in results]
        wers = [r.get('eval_results', {}).get('eval_wer', 0) for r in results]
        cers = [r.get('eval_results', {}).get('eval_cer', 0) for r in results]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Curriculum Learning Training Progress', fontsize=16, fontweight='bold')
        
        # Training loss
        axes[0, 0].plot(stages, train_losses, marker='o', linewidth=2, markersize=8)
        axes[0, 0].set_xlabel('Curriculum Stage', fontsize=12)
        axes[0, 0].set_ylabel('Training Loss', fontsize=12)
        axes[0, 0].set_title('Training Loss vs Stage', fontsize=14)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Evaluation loss
        axes[0, 1].plot(stages, eval_losses, marker='s', color='orange', linewidth=2, markersize=8)
        axes[0, 1].set_xlabel('Curriculum Stage', fontsize=12)
        axes[0, 1].set_ylabel('Evaluation Loss', fontsize=12)
        axes[0, 1].set_title('Evaluation Loss vs Stage', fontsize=14)
        axes[0, 1].grid(True, alpha=0.3)
        
        # WER
        axes[1, 0].plot(stages, wers, marker='^', color='green', linewidth=2, markersize=8)
        axes[1, 0].set_xlabel('Curriculum Stage', fontsize=12)
        axes[1, 0].set_ylabel('Word Error Rate (WER)', fontsize=12)
        axes[1, 0].set_title('WER vs Stage', fontsize=14)
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].invert_yaxis()  # Lower is better
        
        # CER
        axes[1, 1].plot(stages, cers, marker='d', color='red', linewidth=2, markersize=8)
        axes[1, 1].set_xlabel('Curriculum Stage', fontsize=12)
        axes[1, 1].set_ylabel('Character Error Rate (CER)', fontsize=12)
        axes[1, 1].set_title('CER vs Stage', fontsize=14)
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].invert_yaxis()  # Lower is better
        
        plt.tight_layout()
        
        output_file = self.output_dir / "training_curves.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: {output_file}")
        plt.close()
    
    def plot_evaluation_results(self, eval_results):
        """Plot evaluation results across stages"""
        if not eval_results:
            return
        
        df = pd.DataFrame(eval_results)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Model Performance Across Curriculum Stages', fontsize=16, fontweight='bold')
        
        # WER plot
        axes[0].bar(df['stage'], df['wer'], color='steelblue', alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('Curriculum Stage', fontsize=12)
        axes[0].set_ylabel('Word Error Rate (WER)', fontsize=12)
        axes[0].set_title('WER by Stage', fontsize=14)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(df['wer']):
            axes[0].text(df['stage'].iloc[i], v + 0.01, f'{v:.3f}', 
                        ha='center', va='bottom', fontsize=10)
        
        # CER plot
        axes[1].bar(df['stage'], df['cer'], color='coral', alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('Curriculum Stage', fontsize=12)
        axes[1].set_ylabel('Character Error Rate (CER)', fontsize=12)
        axes[1].set_title('CER by Stage', fontsize=14)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(df['cer']):
            axes[1].text(df['stage'].iloc[i], v + 0.005, f'{v:.3f}', 
                        ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        output_file = self.output_dir / "evaluation_results.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Evaluation results saved to: {output_file}")
        plt.close()
    
    def plot_difficulty_analysis(self):
        """Plot performance by difficulty level"""
        # Load test predictions from different stages
        difficulty_data = []
        
        num_stages = self.config['curriculum']['num_stages']
        for stage_num in range(1, num_stages + 1):
            predictions_file = self.results_dir / f"stage_{stage_num}" / "test_predictions.csv"
            
            if not predictions_file.exists():
                continue
            
            df = pd.read_csv(predictions_file)
            
            # Calculate WER and CER for this stage
            from jiwer import wer, cer
            stage_wer = wer(df['reference'].tolist(), df['prediction'].tolist())
            stage_cer = cer(df['reference'].tolist(), df['prediction'].tolist())
            
            difficulty_data.append({
                'stage': stage_num,
                'wer': stage_wer,
                'cer': stage_cer,
                'num_samples': len(df)
            })
        
        if not difficulty_data:
            print("No difficulty analysis data found")
            return
        
        df = pd.DataFrame(difficulty_data)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(df))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, df['wer'], width, label='WER', alpha=0.8)
        bars2 = ax.bar(x + width/2, df['cer'], width, label='CER', alpha=0.8)
        
        ax.set_xlabel('Curriculum Stage', fontsize=12)
        ax.set_ylabel('Error Rate', fontsize=12)
        ax.set_title('Error Rates by Curriculum Stage', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f"Stage {s}" for s in df['stage']])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        output_file = self.output_dir / "difficulty_analysis.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Difficulty analysis saved to: {output_file}")
        plt.close()
    
    def generate_summary_report(self, training_results, eval_results):
        """Generate a comprehensive summary report"""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("Bengali ASR Curriculum Learning - Analysis Report")
        report_lines.append("=" * 80)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Training summary
        if training_results:
            report_lines.append("TRAINING SUMMARY")
            report_lines.append("-" * 80)
            report_lines.append(f"Total Stages: {len(training_results)}")
            report_lines.append("")
            
            for result in training_results:
                stage = result['stage']
                eval_res = result.get('eval_results', {})
                report_lines.append(f"Stage {stage}:")
                report_lines.append(f"  Training Loss: {eval_res.get('train_loss', 'N/A')}")
                report_lines.append(f"  Evaluation Loss: {eval_res.get('eval_loss', 'N/A')}")
                report_lines.append(f"  WER: {eval_res.get('eval_wer', 'N/A')}")
                report_lines.append(f"  CER: {eval_res.get('eval_cer', 'N/A')}")
                report_lines.append("")
        
        # Evaluation summary
        if eval_results:
            report_lines.append("EVALUATION SUMMARY")
            report_lines.append("-" * 80)
            
            df = pd.DataFrame(eval_results)
            report_lines.append(f"Best WER: {df['wer'].min():.4f} (Stage {df.loc[df['wer'].idxmin(), 'stage']})")
            report_lines.append(f"Best CER: {df['cer'].min():.4f} (Stage {df.loc[df['cer'].idxmin(), 'stage']})")
            report_lines.append("")
            report_lines.append("Performance by Stage:")
            for _, row in df.iterrows():
                report_lines.append(f"  Stage {row['stage']}: WER={row['wer']:.4f}, CER={row['cer']:.4f}")
            report_lines.append("")
        
        # Improvement analysis
        if eval_results and len(eval_results) > 1:
            report_lines.append("IMPROVEMENT ANALYSIS")
            report_lines.append("-" * 80)
            
            df = pd.DataFrame(eval_results)
            initial_wer = df.iloc[0]['wer']
            final_wer = df.iloc[-1]['wer']
            wer_improvement = ((initial_wer - final_wer) / initial_wer) * 100
            
            initial_cer = df.iloc[0]['cer']
            final_cer = df.iloc[-1]['cer']
            cer_improvement = ((initial_cer - final_cer) / initial_cer) * 100
            
            report_lines.append(f"WER Improvement: {wer_improvement:.2f}% (from {initial_wer:.4f} to {final_wer:.4f})")
            report_lines.append(f"CER Improvement: {cer_improvement:.2f}% (from {initial_cer:.4f} to {final_cer:.4f})")
            report_lines.append("")
        
        report_lines.append("=" * 80)
        
        # Save report
        report_text = "\n".join(report_lines)
        report_file = self.output_dir / "summary_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\nSummary report saved to: {report_file}")
        print("\n" + report_text)
        
        return report_text
    
    def generate_all_analyses(self):
        """Generate all analyses and reports"""
        print("=" * 60)
        print("Generating Analysis and Reports")
        print("=" * 60)
        
        # Load results
        training_results = self.load_training_results()
        eval_results = self.load_evaluation_results()
        
        # Generate plots
        if training_results:
            print("\n1. Plotting training curves...")
            self.plot_training_curves(training_results)
        
        if eval_results:
            print("\n2. Plotting evaluation results...")
            self.plot_evaluation_results(eval_results)
        
        print("\n3. Plotting difficulty analysis...")
        self.plot_difficulty_analysis()
        
        # Generate summary report
        print("\n4. Generating summary report...")
        self.generate_summary_report(training_results, eval_results)
        
        print("\n" + "=" * 60)
        print("Analysis Complete!")
        print("=" * 60)
        print(f"\nAll results saved to: {self.output_dir}")

def main():
    """Main analysis function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze curriculum learning results")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--results_dir", default="./checkpoints", help="Results directory")
    
    args = parser.parse_args()
    
    analyzer = CurriculumAnalysis(args.config, args.results_dir)
    analyzer.generate_all_analyses()

if __name__ == "__main__":
    main()

