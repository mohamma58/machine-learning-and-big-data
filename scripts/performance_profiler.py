#!/usr/bin/env python3
"""
Network Intrusion Detection System - Performance Profiler
Analyzes and visualizes performance metrics across different pipeline stages
"""

import os
import sys
import json
import argparse
from datetime import datetime

class PerformanceProfiler:
    """
    Performance profiler for NIDS Machine Learning Pipeline
    """
    
    def __init__(self, data_dir='../data'):
        self.data_dir = data_dir
        self.results = {}
        
    def load_results(self):
        """Load results from various pipeline stages"""
        print("="*80)
        print("LOADING PIPELINE RESULTS")
        print("="*80 + "\n")
        
        # Load training results
        training_results_path = os.path.join(self.data_dir, 'training_results.json')
        if os.path.exists(training_results_path):
            with open(training_results_path, 'r') as f:
                self.results['training'] = json.load(f)
            print("✓ Loaded model training results")
        else:
            print("✗ Training results not found")
        
        # Load pipeline summary
        pipeline_summary_path = os.path.join(self.data_dir, 'pipeline_summary.json')
        if os.path.exists(pipeline_summary_path):
            with open(pipeline_summary_path, 'r') as f:
                self.results['pipeline'] = json.load(f)
            print("✓ Loaded pipeline summary")
        else:
            print("✗ Pipeline summary not found")
        
        print()
        
    def analyze_model_performance(self):
        """Analyze and compare model performance metrics"""
        print("="*80)
        print("MODEL PERFORMANCE ANALYSIS")
        print("="*80 + "\n")
        
        if 'training' not in self.results:
            print("No training results available\n")
            return
        
        training_results = self.results['training']
        
        print(f"{'Model':<30} {'Train Acc':>12} {'Val Acc':>12} {'Training Time':>15}")
        print("-"*80)
        
        best_model = None
        best_val_acc = 0
        
        for model_name, metrics in training_results.items():
            model_display = model_name.replace('_', ' ').title()
            train_acc = metrics.get('train_accuracy', 0)
            val_acc = metrics.get('val_accuracy', 0)
            train_time = metrics.get('training_time', 0)
            
            print(f"{model_display:<30} {train_acc:>12.4f} {val_acc:>12.4f} {train_time:>12.2f}s")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model = model_display
        
        print("\n" + "="*80)
        print(f"✓ Best performing model: {best_model}")
        print(f"  Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
        print("="*80 + "\n")
        
    def analyze_training_time(self):
        """Analyze training time for different models"""
        print("="*80)
        print("TRAINING TIME ANALYSIS")
        print("="*80 + "\n")
        
        if 'training' not in self.results:
            print("No training results available\n")
            return
        
        training_results = self.results['training']
        
        print(f"{'Model':<30} {'Time (seconds)':>20} {'Time (minutes)':>20}")
        print("-"*80)
        
        total_time = 0
        fastest_model = None
        fastest_time = float('inf')
        
        for model_name, metrics in training_results.items():
            if 'training_time' in metrics:
                model_display = model_name.replace('_', ' ').title()
                time_sec = metrics['training_time']
                time_min = time_sec / 60
                total_time += time_sec
                
                print(f"{model_display:<30} {time_sec:>20.2f} {time_min:>20.2f}")
                
                if time_sec < fastest_time:
                    fastest_time = time_sec
                    fastest_model = model_display
        
        print("\n" + "-"*80)
        print(f"{'Total Training Time':<30} {total_time:>20.2f} {total_time/60:>20.2f}")
        print(f"\n✓ Fastest model: {fastest_model} ({fastest_time:.2f}s)")
        print("="*80 + "\n")
        
    def analyze_pipeline_execution(self):
        """Analyze overall pipeline execution"""
        print("="*80)
        print("PIPELINE EXECUTION ANALYSIS")
        print("="*80 + "\n")
        
        if 'pipeline' not in self.results:
            print("No pipeline summary available\n")
            return
        
        pipeline = self.results['pipeline']
        
        print(f"Pipeline Start: {pipeline.get('pipeline_start', 'N/A')}")
        print(f"Pipeline End:   {pipeline.get('pipeline_end', 'N/A')}")
        print(f"Total Duration: {pipeline.get('total_duration_minutes', 0):.2f} minutes\n")
        
        if 'stages' in pipeline:
            print("Stage Execution Times:")
            print("-"*80)
            print(f"{'Stage':<30} {'Status':>15} {'Duration':>20}")
            print("-"*80)
            
            for stage_name, stage_info in pipeline['stages'].items():
                status = "SUCCESS" if stage_info.get('success', False) else "FAILED"
                duration = stage_info.get('duration', 0)
                description = stage_info.get('description', stage_name)
                
                print(f"{description:<30} {status:>15} {duration:>17.2f}s")
        
        print("="*80 + "\n")
        
    def generate_report(self):
        """Generate comprehensive performance report"""
        self.load_results()
        self.analyze_model_performance()
        self.analyze_training_time()
        self.analyze_pipeline_execution()
        
        print("="*80)
        print("PERFORMANCE PROFILE COMPLETE")
        print("="*80)
        print("\nData artifacts location: " + os.path.abspath(self.data_dir))
        print()

def main():
    parser = argparse.ArgumentParser(description='Profile NIDS ML Pipeline Performance')
    parser.add_argument('--data-dir', type=str, default='../data',
                       help='Directory containing pipeline results')
    
    args = parser.parse_args()
    
    profiler = PerformanceProfiler(data_dir=args.data_dir)
    profiler.generate_report()
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
