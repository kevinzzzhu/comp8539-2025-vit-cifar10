#!/usr/bin/env python3
"""
Advanced Ablation Study for Vision Transformers
Designed to handle variable dependencies and find optimal combinations
"""

import torch
import torch.nn as nn
import torch.optim as optim
import itertools
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings('ignore')

class AdvancedAblationStudy:
    def __init__(self, model_class, train_loader, test_loader, device):
        self.model_class = model_class
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.results = []
        
        # Define parameter space and constraints
        self.param_space = {
            'patch_size': [2, 4, 8],
            'dim': [96, 192, 384, 512],
            'depth': [4, 6, 8, 12],
            'heads': [1, 3, 6, 8, 12],
            'mlp_ratio': [2, 3, 4],  # mlp_dim = dim * mlp_ratio
            'dropout': [0.0, 0.1, 0.2]
        }
        
        # Define dependency constraints
        self.constraints = {
            # dim must be divisible by heads for attention
            'dim_heads_divisible': lambda params: params['dim'] % params['heads'] == 0,
            
            # Larger patches need fewer layers (patches reduce spatial info)
            'patch_depth_constraint': lambda params: not (params['patch_size'] >= 8 and params['depth'] >= 12),
            
            # Small dimensions don't need many heads
            'dim_heads_ratio': lambda params: not (params['dim'] <= 96 and params['heads'] > 6),
            
            # Computational constraints (rough memory/time limits)
            'computational_limit': lambda params: self._estimate_complexity(params) < 100,
            
            # Avoid degenerate cases
            'avoid_degenerate': lambda params: not (params['patch_size'] >= 8 and params['dim'] <= 96)
        }
    
    def _estimate_complexity(self, params):
        """Rough estimate of computational complexity"""
        num_patches = (32 // params['patch_size']) ** 2
        attention_ops = num_patches ** 2 * params['heads'] * params['depth']
        mlp_ops = num_patches * params['dim'] * params['dim'] * params['mlp_ratio'] * params['depth']
        return (attention_ops + mlp_ops) / 1e6  # Normalize to manageable scale
    
    def _check_constraints(self, params):
        """Check if parameter combination satisfies all constraints"""
        return all(constraint(params) for constraint in self.constraints.values())
    
    def generate_experiment_configs(self, strategy='smart_grid'):
        """Generate experiment configurations using different strategies"""
        
        if strategy == 'full_grid':
            # Full factorial design (expensive but complete)
            configs = list(itertools.product(*self.param_space.values()))
            configs = [dict(zip(self.param_space.keys(), config)) for config in configs]
            
        elif strategy == 'smart_grid':
            # Constraint-aware grid search
            configs = []
            for config in itertools.product(*self.param_space.values()):
                params = dict(zip(self.param_space.keys(), config))
                if self._check_constraints(params):
                    configs.append(params)
                    
        elif strategy == 'latin_hypercube':
            # Latin Hypercube Sampling for efficient exploration
            from scipy.stats import qmc
            n_samples = 50
            sampler = qmc.LatinHypercube(d=len(self.param_space))
            samples = sampler.random(n_samples)
            
            configs = []
            for sample in samples:
                config = {}
                for i, (param, values) in enumerate(self.param_space.items()):
                    idx = int(sample[i] * len(values))
                    config[param] = values[min(idx, len(values)-1)]
                
                if self._check_constraints(config):
                    configs.append(config)
                    
        elif strategy == 'bayesian_optimized':
            # Start with baseline and explore promising regions
            configs = self._bayesian_exploration()
            
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        return configs
    
    def _bayesian_exploration(self):
        """Use Bayesian optimization principles to select experiments"""
        # Start with baseline and known good configurations
        baseline = {'patch_size': 4, 'dim': 384, 'depth': 6, 'heads': 6, 'mlp_ratio': 3, 'dropout': 0.1}
        
        configs = [baseline]
        
        # Add systematic variations around baseline
        variations = [
            # Vary one parameter at a time from baseline
            {**baseline, 'patch_size': 2},
            {**baseline, 'patch_size': 8},
            {**baseline, 'dim': 192},
            {**baseline, 'dim': 512},
            {**baseline, 'depth': 4},
            {**baseline, 'depth': 8},
            {**baseline, 'heads': 3},
            {**baseline, 'heads': 8},
            
            # Promising combinations based on literature
            {'patch_size': 4, 'dim': 512, 'depth': 8, 'heads': 8, 'mlp_ratio': 4, 'dropout': 0.1},
            {'patch_size': 2, 'dim': 384, 'depth': 6, 'heads': 6, 'mlp_ratio': 3, 'dropout': 0.1},
            {'patch_size': 4, 'dim': 192, 'depth': 12, 'heads': 3, 'mlp_ratio': 2, 'dropout': 0.0},
        ]
        
        for config in variations:
            if self._check_constraints(config):
                configs.append(config)
        
        return configs
    
    def run_experiment(self, config, epochs=10, early_stopping_patience=3):
        """Run a single experiment with given configuration"""
        print(f"Running experiment: {config}")
        
        try:
            # Create model with current configuration
            model = self.model_class(
                image_size=32,
                patch_size=config['patch_size'],
                num_classes=10,
                dim=config['dim'],
                depth=config['depth'],
                heads=config['heads'],
                mlp_dim=config['dim'] * config['mlp_ratio'],
                dropout=config['dropout'],
                emb_dropout=config['dropout']
            ).to(self.device)
            
            # Setup training
            optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
            criterion = nn.CrossEntropyLoss()
            
            # Track metrics
            best_val_acc = 0
            patience_counter = 0
            train_losses = []
            val_accs = []
            
            # Training loop with early stopping
            for epoch in range(epochs):
                # Training
                model.train()
                train_loss = 0
                for batch_idx, (data, target) in enumerate(self.train_loader):
                    if batch_idx > 20:  # Limit batches for speed
                        break
                    data, target = data.to(self.device), target.to(self.device)
                    optimizer.zero_grad()
                    output = model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()
                
                # Validation
                model.eval()
                correct = 0
                total = 0
                val_loss = 0
                with torch.no_grad():
                    for batch_idx, (data, target) in enumerate(self.test_loader):
                        if batch_idx > 10:  # Limit for speed
                            break
                        data, target = data.to(self.device), target.to(self.device)
                        output = model(data)
                        val_loss += criterion(output, target).item()
                        pred = output.argmax(dim=1, keepdim=True)
                        correct += pred.eq(target.view_as(pred)).sum().item()
                        total += target.size(0)
                
                val_acc = correct / total
                train_losses.append(train_loss / 21)
                val_accs.append(val_acc)
                
                # Early stopping
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                else:
                    patience_counter += 1
                    
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
                
                print(f"Epoch {epoch+1}: Val Acc = {val_acc:.4f}, Best = {best_val_acc:.4f}")
            
            # Calculate additional metrics
            num_params = sum(p.numel() for p in model.parameters())
            complexity = self._estimate_complexity(config)
            
            result = {
                **config,
                'best_val_acc': best_val_acc,
                'final_val_acc': val_accs[-1],
                'num_params': num_params,
                'complexity': complexity,
                'epochs_trained': len(val_accs),
                'converged': patience_counter < early_stopping_patience
            }
            
            return result
            
        except Exception as e:
            print(f"Experiment failed: {e}")
            return {**config, 'best_val_acc': 0, 'error': str(e)}
    
    def run_ablation_study(self, strategy='smart_grid', max_experiments=20):
        """Run complete ablation study"""
        print(f"Starting ablation study with strategy: {strategy}")
        
        configs = self.generate_experiment_configs(strategy)
        print(f"Generated {len(configs)} experiment configurations")
        
        # Limit experiments if too many
        if len(configs) > max_experiments:
            configs = configs[:max_experiments]
            print(f"Limited to {max_experiments} experiments")
        
        self.results = []
        for i, config in enumerate(configs):
            print(f"\n=== Experiment {i+1}/{len(configs)} ===")
            result = self.run_experiment(config)
            self.results.append(result)
            
            # Save intermediate results
            if (i + 1) % 5 == 0:
                self.save_results(f"ablation_results_checkpoint_{i+1}.csv")
        
        print("\nAblation study completed!")
        return self.results
    
    def analyze_dependencies(self):
        """Analyze parameter dependencies using various methods"""
        if not self.results:
            print("No results to analyze. Run ablation study first.")
            return
        
        df = pd.DataFrame(self.results)
        
        # 1. Correlation Analysis
        print("=== Parameter Correlation Analysis ===")
        numeric_cols = ['patch_size', 'dim', 'depth', 'heads', 'mlp_ratio', 'dropout', 'best_val_acc']
        corr_matrix = df[numeric_cols].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Parameter Correlation Matrix')
        plt.tight_layout()
        plt.savefig('parameter_correlations.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Feature Importance Analysis
        print("\n=== Feature Importance Analysis ===")
        X = df[['patch_size', 'dim', 'depth', 'heads', 'mlp_ratio', 'dropout']].fillna(0)
        y = df['best_val_acc'].fillna(0)
        
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X, y)
        
        importance_df = pd.DataFrame({
            'parameter': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=importance_df, x='importance', y='parameter')
        plt.title('Parameter Importance for Validation Accuracy')
        plt.tight_layout()
        plt.savefig('parameter_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(importance_df)
        
        # 3. Interaction Effects
        print("\n=== Interaction Effects Analysis ===")
        self._analyze_interactions(df)
        
        # 4. Optimal Configurations
        print("\n=== Top Performing Configurations ===")
        top_configs = df.nlargest(5, 'best_val_acc')[['patch_size', 'dim', 'depth', 'heads', 'mlp_ratio', 'dropout', 'best_val_acc']]
        print(top_configs.to_string(index=False))
        
        return df, importance_df
    
    def _analyze_interactions(self, df):
        """Analyze parameter interactions"""
        # Key interactions to examine
        interactions = [
            ('patch_size', 'dim'),
            ('dim', 'heads'),
            ('depth', 'heads'),
            ('dim', 'mlp_ratio'),
            ('patch_size', 'depth')
        ]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, (param1, param2) in enumerate(interactions):
            if i < len(axes):
                pivot_table = df.pivot_table(values='best_val_acc', 
                                           index=param1, 
                                           columns=param2, 
                                           aggfunc='mean')
                
                sns.heatmap(pivot_table, annot=True, fmt='.3f', ax=axes[i], cmap='viridis')
                axes[i].set_title(f'{param1} vs {param2}')
        
        # Remove empty subplot
        if len(interactions) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.tight_layout()
        plt.savefig('parameter_interactions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def recommend_configurations(self, top_k=3):
        """Recommend optimal configurations based on analysis"""
        if not self.results:
            print("No results available. Run ablation study first.")
            return []
        
        df = pd.DataFrame(self.results)
        
        # Multi-objective optimization considering accuracy, efficiency, and robustness
        df['efficiency_score'] = 1 / (df['num_params'] / 1e6 + 1)  # Prefer fewer parameters
        df['robustness_score'] = (df['best_val_acc'] - df['final_val_acc'].abs()).clip(0, 1)  # Stable training
        
        # Combined score
        df['combined_score'] = (0.6 * df['best_val_acc'] + 
                               0.2 * df['efficiency_score'] + 
                               0.2 * df['robustness_score'])
        
        recommendations = df.nlargest(top_k, 'combined_score')
        
        print(f"\n=== Top {top_k} Recommended Configurations ===")
        for i, (_, config) in enumerate(recommendations.iterrows()):
            print(f"\nConfiguration {i+1}:")
            print(f"  Patch Size: {config['patch_size']}")
            print(f"  Dimensions: {config['dim']}")
            print(f"  Depth: {config['depth']}")
            print(f"  Heads: {config['heads']}")
            print(f"  MLP Ratio: {config['mlp_ratio']}")
            print(f"  Dropout: {config['dropout']}")
            print(f"  Validation Accuracy: {config['best_val_acc']:.4f}")
            print(f"  Parameters: {config['num_params']:,}")
            print(f"  Combined Score: {config['combined_score']:.4f}")
        
        return recommendations
    
    def save_results(self, filename):
        """Save results to CSV"""
        if self.results:
            df = pd.DataFrame(self.results)
            df.to_csv(filename, index=False)
            print(f"Results saved to {filename}")

def create_visualization_dashboard(results_df):
    """Create comprehensive visualization dashboard"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Accuracy vs Parameters
    axes[0,0].scatter(results_df['num_params'], results_df['best_val_acc'], alpha=0.6)
    axes[0,0].set_xlabel('Number of Parameters')
    axes[0,0].set_ylabel('Best Validation Accuracy')
    axes[0,0].set_title('Accuracy vs Model Size')
    
    # 2. Patch Size Impact
    patch_grouped = results_df.groupby('patch_size')['best_val_acc'].agg(['mean', 'std'])
    axes[0,1].bar(patch_grouped.index, patch_grouped['mean'], yerr=patch_grouped['std'])
    axes[0,1].set_xlabel('Patch Size')
    axes[0,1].set_ylabel('Mean Validation Accuracy')
    axes[0,1].set_title('Impact of Patch Size')
    
    # 3. Dimension Impact
    dim_grouped = results_df.groupby('dim')['best_val_acc'].agg(['mean', 'std'])
    axes[0,2].bar(dim_grouped.index, dim_grouped['mean'], yerr=dim_grouped['std'])
    axes[0,2].set_xlabel('Embedding Dimension')
    axes[0,2].set_ylabel('Mean Validation Accuracy')
    axes[0,2].set_title('Impact of Embedding Dimension')
    
    # 4. Depth vs Heads interaction
    pivot = results_df.pivot_table(values='best_val_acc', index='depth', columns='heads', aggfunc='mean')
    sns.heatmap(pivot, annot=True, fmt='.3f', ax=axes[1,0], cmap='viridis')
    axes[1,0].set_title('Depth vs Heads Interaction')
    
    # 5. Complexity vs Accuracy
    axes[1,1].scatter(results_df['complexity'], results_df['best_val_acc'], alpha=0.6)
    axes[1,1].set_xlabel('Computational Complexity')
    axes[1,1].set_ylabel('Best Validation Accuracy')
    axes[1,1].set_title('Efficiency Frontier')
    
    # 6. Training Convergence
    converged = results_df[results_df['converged'] == True]['best_val_acc']
    not_converged = results_df[results_df['converged'] == False]['best_val_acc']
    
    axes[1,2].hist([converged, not_converged], bins=20, alpha=0.7, 
                   label=['Converged', 'Not Converged'])
    axes[1,2].set_xlabel('Best Validation Accuracy')
    axes[1,2].set_ylabel('Frequency')
    axes[1,2].set_title('Convergence Analysis')
    axes[1,2].legend()
    
    plt.tight_layout()
    plt.savefig('ablation_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()

# Usage Example
if __name__ == "__main__":
    print("Advanced Ablation Study for Vision Transformers")
    print("This script provides comprehensive analysis of parameter dependencies")
    print("Import this module in your notebook and use the AdvancedAblationStudy class")