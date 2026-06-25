#!/usr/bin/env python3
"""
Simple Dependency Analysis for ViT Ablation Studies
Quick implementation you can add to your existing notebook
"""

import torch
import itertools
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def analyze_vit_dependencies(results_list):
    """
    Analyze dependencies from ablation study results
    
    Args:
        results_list: List of dictionaries with experiment results
                     Each dict should have: patch_size, dim, depth, heads, best_val_acc
    """
    df = pd.DataFrame(results_list)
    
    # 1. Correlation Analysis
    print("=== Parameter Correlation Analysis ===")
    numeric_cols = ['patch_size', 'dim', 'depth', 'heads', 'best_val_acc']
    corr_matrix = df[numeric_cols].corr()
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.3f')
    plt.title('Parameter Correlation Matrix')
    plt.tight_layout()
    plt.show()
    
    # 2. Key Interactions
    print("\\n=== Key Parameter Interactions ===")
    
    # Patch size vs accuracy by model dimension
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    for dim in df['dim'].unique():
        subset = df[df['dim'] == dim]
        if len(subset) > 1:
            plt.plot(subset['patch_size'], subset['best_val_acc'], 'o-', label=f'dim={dim}')
    plt.xlabel('Patch Size')
    plt.ylabel('Validation Accuracy')
    plt.title('Patch Size vs Accuracy by Dimension')
    plt.legend()
    
    # Depth vs heads interaction
    plt.subplot(1, 3, 2)
    pivot = df.pivot_table(values='best_val_acc', index='depth', columns='heads', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='viridis')
    plt.title('Depth vs Heads Interaction')
    
    # Dimension vs heads constraint
    plt.subplot(1, 3, 3)
    df['dim_heads_ratio'] = df['dim'] / df['heads']
    plt.scatter(df['dim_heads_ratio'], df['best_val_acc'], alpha=0.7)
    plt.xlabel('Dim/Heads Ratio')
    plt.ylabel('Validation Accuracy')
    plt.title('Dimension-Heads Ratio Impact')
    
    plt.tight_layout()
    plt.show()
    
    return df

def generate_smart_configs(baseline_config, param_ranges):
    """
    Generate smart configuration combinations that respect dependencies
    
    Args:
        baseline_config: Dict with baseline configuration
        param_ranges: Dict with parameter ranges to explore
    """
    configs = [baseline_config]  # Start with baseline
    
    # Single parameter variations
    for param, values in param_ranges.items():
        for value in values:
            if value != baseline_config[param]:
                config = baseline_config.copy()
                config[param] = value
                
                # Check constraints
                if is_valid_config(config):
                    configs.append(config)
    
    # Smart combinations based on dependencies
    smart_combinations = [
        # Small patches + smaller models
        {'patch_size': 2, 'dim': 192, 'depth': 6, 'heads': 3},
        {'patch_size': 2, 'dim': 256, 'depth': 8, 'heads': 4},
        
        # Large patches + deeper models
        {'patch_size': 8, 'dim': 384, 'depth': 8, 'heads': 6},
        {'patch_size': 8, 'dim': 512, 'depth': 12, 'heads': 8},
        
        # Balanced configurations
        {'patch_size': 4, 'dim': 384, 'depth': 6, 'heads': 6},
        {'patch_size': 4, 'dim': 512, 'depth': 8, 'heads': 8},
    ]
    
    for combo in smart_combinations:
        config = baseline_config.copy()
        config.update(combo)
        if is_valid_config(config):
            configs.append(config)
    
    # Remove duplicates
    unique_configs = []
    for config in configs:
        if config not in unique_configs:
            unique_configs.append(config)
    
    return unique_configs

def is_valid_config(config):
    """Check if configuration satisfies key constraints"""
    
    # Constraint 1: dim must be divisible by heads
    if config['dim'] % config['heads'] != 0:
        return False
    
    # Constraint 2: Avoid extreme combinations
    if config['patch_size'] >= 8 and config['dim'] <= 96:
        return False
    
    # Constraint 3: Computational limit (rough estimate)
    num_patches = (32 // config['patch_size']) ** 2
    complexity = num_patches * config['dim'] * config['depth'] * config['heads']
    if complexity > 5e7:  # Adjust threshold based on your resources
        return False
    
    return True

def quick_dependency_analysis(run_ablation_func, baseline_config=None):
    """
    Quick dependency analysis using your existing run_ablation function
    
    Args:
        run_ablation_func: Your existing function that takes **kwargs and returns accuracy
        baseline_config: Baseline configuration dict
    """
    
    if baseline_config is None:
        baseline_config = {
            'patch_size': 4,
            'dim': 256,
            'depth': 6,
            'heads': 8,
            'mlp_ratio': 2,
            'dropout': 0.1
        }
    
    param_ranges = {
        'patch_size': [2, 4, 8],
        'dim': [96, 192, 256, 384],
        'depth': [4, 6, 8],
        'heads': [3, 6, 8, 12]
    }
    
    # Generate smart configurations
    configs = generate_smart_configs(baseline_config, param_ranges)
    print(f"Generated {len(configs)} smart configurations")
    
    # Run experiments
    results = []
    for i, config in enumerate(configs):
        print(f"\\nRunning experiment {i+1}/{len(configs)}: {config}")
        
        try:
            accuracy = run_ablation_func(**config)
            result = {**config, 'best_val_acc': accuracy}
            results.append(result)
            print(f"Result: {accuracy:.4f}")
        except Exception as e:
            print(f"Failed: {e}")
    
    # Analyze results
    if results:
        df = analyze_vit_dependencies(results)
        
        # Print top configurations
        print("\\n=== Top 5 Configurations ===")
        top_5 = df.nlargest(5, 'best_val_acc')
        for i, (_, row) in enumerate(top_5.iterrows()):
            print(f"{i+1}. patch={row['patch_size']}, dim={row['dim']}, depth={row['depth']}, heads={row['heads']} -> {row['best_val_acc']:.4f}")
        
        return df
    else:
        print("No successful experiments to analyze")
        return None

# Example usage for your notebook:
"""
# In your notebook, replace the simple ablation loop with:

def your_run_ablation(patch_size=4, dim=256, depth=6, heads=8, mlp_ratio=2, dropout=0.1):
    # Your existing ablation function code here
    # Return the best validation accuracy
    pass

# Run smart dependency analysis
results_df = quick_dependency_analysis(your_run_ablation)

# Or if you already have results, analyze them:
# results_list = [
#     {'patch_size': 2, 'dim': 256, 'depth': 6, 'heads': 8, 'best_val_acc': 0.75},
#     {'patch_size': 4, 'dim': 256, 'depth': 6, 'heads': 8, 'best_val_acc': 0.78},
#     # ... more results
# ]
# analyze_vit_dependencies(results_list)
"""