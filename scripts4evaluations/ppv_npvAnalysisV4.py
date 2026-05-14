# -*- coding: utf-8 -*-
"""
Created on Sat Sep 20 19:16:09 2025

@author: mohae
"""

#!/usr/bin/env python3
"""
Quick Classification Metrics Calculator
Simple script to compute essential classification metrics
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle


def calculate_all_metrics(y_true, y_pred, y_proba=None):
    """
    Calculate comprehensive classification metrics including NPV and PPV
    
    Parameters:
    y_true: Ground truth labels
    y_pred: Predicted labels  
    y_proba: Predicted probabilities (optional)
    
    Returns:
    Dictionary with all metrics
    """
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)  # Same as PPV
    recall = recall_score(y_true, y_pred)        # Same as Sensitivity/TPR
    f1 = f1_score(y_true, y_pred)
    
    # Clinical metrics
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0    # Positive Predictive Value
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0    # Negative Predictive Value
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Same as Recall/TPR
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
    
    # Additional rates
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0    # False Positive Rate
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0    # False Negative Rate
    fdr = fp / (fp + tp) if (fp + tp) > 0 else 0    # False Discovery Rate
    for_rate = fn / (fn + tn) if (fn + tn) > 0 else 0  # False Omission Rate
    
    # Likelihood ratios
    lr_positive = sensitivity / fpr if fpr > 0 else float('inf')
    lr_negative = fnr / specificity if specificity > 0 else float('inf')
    
    # Diagnostic odds ratio
    dor = lr_positive / lr_negative if lr_negative > 0 else float('inf')
    
    # Balanced accuracy
    balanced_acc = (sensitivity + specificity) / 2
    
    # Youden's J statistic
    youden_j = sensitivity + specificity - 1
    
    metrics = {
        # Confusion matrix components
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        
        # Basic metrics
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'f1_score': f1,
        
        # Clinical metrics (main focus)
        'ppv_positive_predictive_value': ppv,
        'npv_negative_predictive_value': npv,
        'sensitivity_recall_tpr': sensitivity,
        'specificity_tnr': specificity,
        'precision': precision,  # Same as PPV
        
        # Error rates
        'false_positive_rate': fpr,
        'false_negative_rate': fnr,
        'false_discovery_rate': fdr,
        'false_omission_rate': for_rate,
        
        # Advanced metrics
        'likelihood_ratio_positive': lr_positive,
        'likelihood_ratio_negative': lr_negative,
        'diagnostic_odds_ratio': dor,
        'youden_j_statistic': youden_j,
        
        # Sample sizes
        'total_samples': len(y_true),
        'positive_samples': tp + fn,
        'negative_samples': tn + fp,
        'prevalence': (tp + fn) / len(y_true)
    }
    
    # Add probabilistic metrics if available
    if y_proba is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_proba)
            brier_score = np.mean((y_proba - y_true) ** 2)
            
            metrics.update({
                'roc_auc': roc_auc,
                'brier_score': brier_score
            })
        except Exception as e:
            print(f"Warning: Could not compute probabilistic metrics: {e}")
    
    return metrics


import ast
def analyze_data(df, test_only=True, use_cp_predictionset=True):
    """Analyze classification results from CSV file"""
    
    #print(f"📂 Loading {csv_file}...")
    
    # Load data
    #df = pd.read_csv(csv_file)
    
    # Filter to test set if specified
    if test_only and 'tag_4calibrationSet' in df.columns:
        df = df[df['tag_4calibrationSet'] == 0]
        print(f"📊 Using test set: {len(df)} samples")
    else:
        print(f"📊 Using all data: {len(df)} samples")
    
    # Remove missing values
    df = df.dropna(subset=['label', 'prediction'])
    
    # Extract data
    y_true = df['label'].values
    y_pred = df['prediction'].values
    y_proba = df['prob_class_1'].values if 'prob_class_1' in df.columns else None
    
    # Calculate metrics
    metrics = calculate_all_metrics(y_true, y_pred, y_proba)
    
    if use_cp_predictionset:
        df["conf_pred_set"] = df["conf_pred_set"].apply(ast.literal_eval)
        df["conf_label"] = df["conf_pred_set"].apply(lambda x: x[0] if len(x)==1 else None)
        #df.to_csv('tmp.csv')
        y_pred = df['conf_label'].values
        # Calculate metrics
        metrics = calculate_all_metrics(y_true, y_pred, y_proba)
        
    
    return metrics, df

def print_detailed_report(metrics):
    """Print comprehensive metrics report"""
    
    print("\n" + "="*70)
    print("📊 COMPREHENSIVE CLASSIFICATION METRICS REPORT")
    print("="*70)
    
    # Dataset summary
    print(f"\n📈 DATASET SUMMARY:")
    print(f"Total samples:      {metrics['total_samples']}")
    print(f"Positive samples:   {metrics['positive_samples']} ({metrics['prevalence']:.1%})")
    print(f"Negative samples:   {metrics['negative_samples']} ({1-metrics['prevalence']:.1%})")
    
    # Confusion matrix
    print(f"\n📊 CONFUSION MATRIX:")
    print(f"                    Predicted")
    print(f"                    0     1")
    print(f"Actual 0          {metrics['true_negatives']:3d}   {metrics['false_positives']:3d}")
    print(f"Actual 1          {metrics['false_negatives']:3d}   {metrics['true_positives']:3d}")
    
    # Main performance metrics
    print(f"\n🎯 MAIN PERFORMANCE METRICS:")
    print(f"Accuracy:           {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Balanced Accuracy:  {metrics['balanced_accuracy']:.4f} ({metrics['balanced_accuracy']*100:.2f}%)")
    print(f"F1-Score:           {metrics['f1_score']:.4f}")
    
    # Clinical metrics (MOST IMPORTANT)
    print(f"\n🏥 CLINICAL METRICS:")
    print(f"{'='*50}")
    print(f"PPV (Positive Predictive Value): {metrics['ppv_positive_predictive_value']:.4f} ({metrics['ppv_positive_predictive_value']*100:.2f}%)")
    print(f"  → Of all positive predictions, {metrics['ppv_positive_predictive_value']*100:.1f}% were actually positive")
    print(f"NPV (Negative Predictive Value): {metrics['npv_negative_predictive_value']:.4f} ({metrics['npv_negative_predictive_value']*100:.2f}%)")
    print(f"  → Of all negative predictions, {metrics['npv_negative_predictive_value']*100:.1f}% were actually negative")
    print(f"Sensitivity (Recall):            {metrics['sensitivity_recall_tpr']:.4f} ({metrics['sensitivity_recall_tpr']*100:.2f}%)")
    print(f"  → Of all actual positives, {metrics['sensitivity_recall_tpr']*100:.1f}% were detected")
    print(f"Specificity:                     {metrics['specificity_tnr']:.4f} ({metrics['specificity_tnr']*100:.2f}%)")
    print(f"  → Of all actual negatives, {metrics['specificity_tnr']*100:.1f}% were correctly identified")
    
    # Error rates
    print(f"\n❌ ERROR RATES:")
    print(f"False Positive Rate:  {metrics['false_positive_rate']:.4f} ({metrics['false_positive_rate']*100:.2f}%)")
    print(f"False Negative Rate:  {metrics['false_negative_rate']:.4f} ({metrics['false_negative_rate']*100:.2f}%)")
    print(f"False Discovery Rate: {metrics['false_discovery_rate']:.4f} ({metrics['false_discovery_rate']*100:.2f}%)")
    print(f"False Omission Rate:  {metrics['false_omission_rate']:.4f} ({metrics['false_omission_rate']*100:.2f}%)")
    
    # Advanced metrics
    print(f"\n🔬 ADVANCED DIAGNOSTIC METRICS:")
    if metrics['likelihood_ratio_positive'] != float('inf'):
        print(f"Likelihood Ratio (+): {metrics['likelihood_ratio_positive']:.2f}")
    else:
        print(f"Likelihood Ratio (+): ∞ (perfect specificity)")
    
    if metrics['likelihood_ratio_negative'] != float('inf'):
        print(f"Likelihood Ratio (-): {metrics['likelihood_ratio_negative']:.4f}")
    else:
        print(f"Likelihood Ratio (-): ∞")
    
    if metrics['diagnostic_odds_ratio'] != float('inf'):
        print(f"Diagnostic Odds Ratio: {metrics['diagnostic_odds_ratio']:.2f}")
    else:
        print(f"Diagnostic Odds Ratio: ∞")
    
    print(f"Youden's J Statistic: {metrics['youden_j_statistic']:.4f}")
    
    # Probabilistic metrics
    if 'roc_auc' in metrics:
        print(f"\n📈 PROBABILISTIC METRICS:")
        print(f"ROC AUC:       {metrics['roc_auc']:.4f}")
        print(f"Brier Score:   {metrics['brier_score']:.4f} (lower is better)")

def create_metrics_visualization(metrics, save_path=None):
    """Create visualization of key metrics"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Confusion Matrix
    cm_data = np.array([[metrics['true_negatives'], metrics['false_positives']],
                        [metrics['false_negatives'], metrics['true_positives']]])
    
    sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['Predicted 0', 'Predicted 1'],
                yticklabels=['Actual 0', 'Actual 1'],
                cbar_kws={'label': 'Count'})
    ax1.set_title('Confusion Matrix', fontweight='bold')
    
    # 2. Main Performance Metrics
    perf_metrics = ['accuracy', 'sensitivity_recall_tpr', 'specificity_tnr', 
                   'ppv_positive_predictive_value', 'npv_negative_predictive_value']
    perf_values = [metrics[m] for m in perf_metrics]
    perf_labels = ['Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV']
    
    bars = ax2.bar(perf_labels, perf_values, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 'plum'])
    ax2.set_ylim(0, 1)
    ax2.set_ylabel('Score')
    ax2.set_title('Key Performance Metrics', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars, perf_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Error Rates
    error_metrics = ['false_positive_rate', 'false_negative_rate', 
                    'false_discovery_rate', 'false_omission_rate']
    error_values = [metrics[m] for m in error_metrics]
    error_labels = ['FPR', 'FNR', 'FDR', 'FOR']
    
    bars = ax3.bar(error_labels, error_values, color=['salmon', 'orange', 'pink', 'lightblue'])
    ax3.set_ylim(0, max(error_values) * 1.2)
    ax3.set_ylabel('Error Rate')
    ax3.set_title('Error Rates', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar, value in zip(bars, error_values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + max(error_values)*0.02,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Clinical Summary Text
    ax4.axis('off')
    
    summary_text = f"""
    📊 CLINICAL METRICS SUMMARY
    
    ✅ Positive Predictive Value (PPV): {metrics['ppv_positive_predictive_value']:.1%}
       When model predicts positive, it's correct {metrics['ppv_positive_predictive_value']:.1%} of the time
    
    ✅ Negative Predictive Value (NPV): {metrics['npv_negative_predictive_value']:.1%}  
       When model predicts negative, it's correct {metrics['npv_negative_predictive_value']:.1%} of the time
    
    🔍 Sensitivity: {metrics['sensitivity_recall_tpr']:.1%}
       Detects {metrics['sensitivity_recall_tpr']:.1%} of all positive cases
    
    🚫 Specificity: {metrics['specificity_tnr']:.1%}
       Correctly identifies {metrics['specificity_tnr']:.1%} of all negative cases
    
    📈 Overall Accuracy: {metrics['accuracy']:.1%}
    
    Key Insight:
    {"High NPV suggests good ruling-out ability" if metrics['npv_negative_predictive_value'] > 0.9 else "NPV could be improved"}
    {"High PPV suggests good confirmation ability" if metrics['ppv_positive_predictive_value'] > 0.8 else "PPV indicates some false positives"}
    """
    
    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.3))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📁 Visualization saved to: {save_path}")
    
    plt.show()

def compare_methods_npv_ppv(file_list):
    """Compare NPV and PPV across multiple methods"""
    
    print("\n" + "="*80)
    print("🔍 COMPARING NPV AND PPV ACROSS METHODS")
    print("="*80)
    
    results = {}
    
    for file_path in file_list:
        try:
            method_name = file_path.replace('predictions_', '').replace('_conformal.csv', '')
            metrics, _ = analyze_data(file_path)
            results[method_name] = metrics
            print(f"✅ Processed {method_name}")
        except Exception as e:
            print(f"❌ Error processing {file_path}: {e}")
    
    if len(results) > 1:
        # Create comparison DataFrame
        comparison_metrics = [
            'accuracy', 'ppv_positive_predictive_value', 'npv_negative_predictive_value',
            'sensitivity_recall_tpr', 'specificity_tnr', 'f1_score'
        ]
        
        comparison_data = []
        for method, metrics in results.items():
            row = {'Method': method}
            for metric in comparison_metrics:
                row[metric] = metrics[metric]
            comparison_data.append(row)
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Pretty print table
        print(f"\n📊 COMPARISON TABLE:")
        print("-" * 90)
        print(f"{'Method':<15} {'Accuracy':<10} {'PPV':<10} {'NPV':<10} {'Sensitivity':<12} {'Specificity':<12} {'F1':<10}")
        print("-" * 90)
        
        for _, row in df_comparison.iterrows():
            print(f"{row['Method']:<15} "
                  f"{row['accuracy']:<10.4f} "
                  f"{row['ppv_positive_predictive_value']:<10.4f} "
                  f"{row['npv_negative_predictive_value']:<10.4f} "
                  f"{row['sensitivity_recall_tpr']:<12.4f} "
                  f"{row['specificity_tnr']:<12.4f} "
                  f"{row['f1_score']:<10.4f}")
        
        # Find best methods
        best_ppv = df_comparison.loc[df_comparison['ppv_positive_predictive_value'].idxmax(), 'Method']
        best_npv = df_comparison.loc[df_comparison['npv_negative_predictive_value'].idxmax(), 'Method']
        best_accuracy = df_comparison.loc[df_comparison['accuracy'].idxmax(), 'Method']
        
        print(f"\n🏆 BEST PERFORMERS:")
        print(f"Highest PPV: {best_ppv} ({df_comparison['ppv_positive_predictive_value'].max():.4f})")
        print(f"Highest NPV: {best_npv} ({df_comparison['npv_negative_predictive_value'].max():.4f})")
        print(f"Highest Accuracy: {best_accuracy} ({df_comparison['accuracy'].max():.4f})")
        
        # Save comparison
        df_comparison.to_csv('methods_comparison_npv_ppv.csv', index=False)
        print(f"\n📁 Comparison saved to: methods_comparison_npv_ppv.csv")
        
        return df_comparison
    
    return results


import numpy as np

def tune_tau_for_target_risk(y_true, y_pred, uq, target_risk, return_details=False):
    """
    Return the uncertainty threshold tau such that, when you KEEP all items with u <= tau,
    the error (risk) on the kept set is <= target_risk AND coverage is as large as possible.

    Assumes: lower uncertainty = more certain. Uses predicted label equality for risk.

    Parameters
    ----------
    y_true, y_pred : array-like
    uq            : array-like (continuous uncertainty; lower=better)
    target_risk   : float in [0,1]
    return_details: if True, also return (coverage_at_tau, risk_at_tau)

    Returns
    -------
    tau                          (float or None if target not achievable)
    (optional) coverage_at_tau   (float)
               risk_at_tau       (float)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    uq     = np.asarray(uq, dtype=float)

    # Drop NaNs consistently
    mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isnan(uq))
    y_true, y_pred, uq = y_true[mask], y_pred[mask], uq[mask]

    if y_true.size == 0:
        out = (None,) if not return_details else (None, 0.0, np.nan)
        return out if len(out) > 1 else out[0]

    # Sort by uncertainty (low -> high)
    order = np.argsort(uq)
    y_true, y_pred, uq = y_true[order], y_pred[order], uq[order]

    correct  = (y_true == y_pred).astype(float)
    n        = len(uq)
    coverage = np.arange(1, n + 1, dtype=float) / n
    acc      = np.cumsum(correct) / np.arange(1, n + 1, dtype=float)
    risk     = 1.0 - acc

    ok = np.where(risk <= float(target_risk))[0]
    if ok.size == 0:
        # Target not achievable even at the most selective end
        if return_details:
            return None, 0.0, float(risk[0])
        return None

    i   = ok[-1]              # largest coverage meeting the target
    tau = float(uq[i])

    if return_details:
        return tau, float(coverage[i]), float(risk[i])
    return tau


def tau_for_review_budget(uq, budget_frac):
    """
    Return the uncertainty threshold tau that keeps the lowest-uncertainty
    (1 - budget_frac) fraction. Use KEEP rule: u <= tau.

    Parameters
    ----------
    uq          : array-like (continuous uncertainty; lower=better)
    budget_frac : float in [0,1]  (fraction to send to review/reject)

    Returns
    -------
    tau : float
    """
    uq = np.asarray(uq, dtype=float)
    uq = uq[~np.isnan(uq)]
    n  = uq.size
    if n == 0:
        return None

    b = float(budget_frac)
    if b < 0.0: b = 0.0
    if b > 1.0: b = 1.0

    # Keep fraction = 1 - b. Convert to count (at least 1, at most n).
    k = int(np.ceil((1.0 - b) * n))
    k = max(1, min(k, n))

    # k-th order statistic (1-indexed -> k-1)
    tau = float(np.partition(uq, k - 1)[k - 1])
    return tau


import json
# Example usage
if __name__ == "__main__":
    
    print("🚀 CLASSIFICATION METRICS WITH NPV AND PPV")
    print("="*60)
    

    saveFilename = './figures_tables/ppv_DR_ViT.pdf'
    
    csv_files= [    
    '../Outputs/CELoss/DR_ViT_ensemble_1/predictions_None_conformal.csv',        
    '../Outputs/CELoss/DR_ViT_ensemble_1/predictions_McDropout_conformal.csv',
    '../Outputs/CELoss/DR_ViT_ensemble_1/predictions_DeepEnsemble_conformal.csv',    
    '../Outputs/CELoss/DR_ViT_ensemble_1/predictions_DeepEnsemble_conformal.csv',    
    '../Outputs/CELoss/DR_ViT_ensemble_1/predictions_TTA_conformal.csv',
    ]
    
    Models =['Baseline (no UQ)', 'MC Dropout', 'Deep Ensemble (var)', 'Deep Ensemble (total)', 'TTA']
    
    dic_results={}
    
    for  i,   csv_file in enumerate(csv_files):
        
        model_name = Models[i]

        print('===========> ', )
        
        npvs, ppvs, lengths, taus = [], [], [], []
        target_risks = []
        
        df = pd.read_csv(csv_file)
        if model_name=='Deep Ensemble (total)':
            df['uncertainty_class_1'] = df['uncertainty']
        
        df_calibrationSet = df[df['tag_4calibrationSet'] == 1].copy()
        df = df[df['tag_4calibrationSet'] != 1].copy()
        
        
        # Single file analysis
        metrics, df = analyze_data(df, test_only=True, use_cp_predictionset=False)
        len_orig = len(df)
        npv, ppv = metrics['npv_negative_predictive_value'], metrics['ppv_positive_predictive_value']
        npvs.append(npv)
        ppvs.append(ppv)
        lengths.append(len(df)/len_orig)
        taus.append(np.nan)
        target_risks.append(np.nan)
        #print_detailed_report(metrics)
        print('---> NPV: ', npv)
        print('---> PPV: ', ppv)
        
        df_cp = df[df['isUncertain'] != 1].copy()
        metrics_cp, df_cp = analyze_data(df_cp, test_only=True, use_cp_predictionset=False)
        npv, ppv = metrics_cp['npv_negative_predictive_value'], metrics_cp['ppv_positive_predictive_value']
        npvs.append(npv)
        ppvs.append(ppv)
        lengths.append(len(df_cp)/len_orig)
        taus.append(np.nan)
        target_risks.append(np.nan)
        print('---> NPV cp: ', npv)
        print('---> PPV cp: ', ppv)
        #print_detailed_report(metrics_cp)
        
                        
        for target_risk in np.linspace(0.2, 0.02, 15):
            try:             
                threshold_tau = tune_tau_for_target_risk(df_calibrationSet['label'], df_calibrationSet['prediction'], df_calibrationSet['uncertainty_class_1'], target_risk)            
                df_cp_thresh = df_cp[df_cp['uncertainty_class_1'] < threshold_tau].copy()            
                tau = threshold_tau
                lenDf = len(df_cp_thresh)/len_orig
                #print(len(df_cp_thresh))
                metrics_cp_thresh, df_cp_thresh = analyze_data(df_cp_thresh, test_only=True, 
                                                               use_cp_predictionset=True)
                npv, ppv = metrics_cp_thresh['npv_negative_predictive_value'], metrics_cp_thresh['ppv_positive_predictive_value']
                print('---> threshold_tau', threshold_tau)
                print('---> NPV cp_thresh: ', npv)
                print('---> PPV cp_thresh: ', ppv)
                if npv==0:
                    npv=np.nan
            except:
                print('no uncertainty available')
                npv=np.nan
                ppv=np.nan
                lenDf = 0
                tau=np.nan
    
            npvs.append(npv)
            ppvs.append(ppv)
            lengths.append(lenDf)
            taus.append(tau)
            target_risks.append(target_risk)

        
        dic_results[model_name]={"npvs": npvs, 
                                 "ppvs": ppvs,
                                 "lengths":lengths,
                                 "taus":taus,
                                 "target_risks": target_risks}

        # with open("my_data.pkl", "wb") as f:
        #     pickle.dump(dic_results, f)
            


        with open("dic_results.json", "w") as f:
            json.dump(dic_results, f)

            
###########################
########## PLOTs
############################
import matplotlib.pyplot as plt
import numpy as np
import json
from matplotlib.lines import Line2D

# Load JSON file
with open("dic_results.json", "r") as f:
    dic_results = json.load(f)

models = list(dic_results.keys())
n_policies = len(next(iter(dic_results.values()))["ppvs"])
policies = [f"p{i+1}" for i in range(n_policies)]

# Assign consistent colors for models
# colors = {
#     "None": "tab:blue",
#     "MC": "tab:orange",
#     "DE": "tab:green",
#     "TTA": "tab:red"
# }

# Define the methods and corresponding files we want to plot
METHODS_TO_PLOT = {
    'Baseline (no UQ)': (),
    'MC Dropout': (),
    'TTA': (),
    'Deep Ensemble (var)': (),
    'Deep Ensemble (total)': ()
}

# Use the same professional color palette as the other script
method_colors = sns.color_palette("colorblind", len(METHODS_TO_PLOT))
colors = {method: color for method, color in zip(METHODS_TO_PLOT.keys(), method_colors)}

# --- Create 5 subplots (TargetRisk + 4 metrics) ---
fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True,
                         gridspec_kw={'height_ratios':[1,1,1,1,1]})

x = np.arange(len(policies))  # base positions
bar_width = 0.15
x_center = x + bar_width*(len(models)-1)/2  # centers of grouped bars

# --- Subplot 1: 
ax_tr = axes[0]
target_risks = [y if y is not None else np.nan 
                for y in dic_results["Baseline (no UQ)"]["target_risks"]]  # take from any model
ax_tr.bar(x_center, target_risks, width=0.4, color="gray", alpha=0.6)
ax_tr.set_ylabel("Target Risk")
# Add dashed line at y=0.02
ax_tr.axhline(y=0.02, color="red", linestyle="--", linewidth=1)
#ax_tr.set_ylim([0, max(target_risks)*1.1])
ax_tr.grid(True)

# --- Subplot  ---
ax_ppv = axes[3]
for model in models:
    ppvs = [y if y is not None else np.nan for y in dic_results[model]["ppvs"]]
    ax_ppv.plot(x_center, ppvs, marker="o", color=colors[model])
ax_ppv.set_ylabel("PPV")
ax_ppv.set_ylim([0, 1.1])
ax_ppv.grid(True)

# --- Subplot  ---
ax_npv = axes[4]
for model in models:
    npvs = [y if y is not None else np.nan for y in dic_results[model]["npvs"]]
    ax_npv.plot(x_center, npvs, marker="o", color=colors[model])
ax_npv.set_ylabel("NPV")
ax_npv.set_ylim([0., 1.1])  # zoom near 1
ax_npv.grid(True)

# --- Subplot  ---
ax_len = axes[2]
for model in models:
    lengths = [y if y is not None else np.nan for y in dic_results[model]["lengths"]]
    ax_len.plot(x_center, lengths, marker="o", color=colors[model])
ax_len.set_ylabel("Coverage")
ax_len.grid(True)

# --- Subplot 5: 
ax_tau = axes[1]
for i, model in enumerate(models):
    taus = [y if y is not None else np.nan for y in dic_results[model]["taus"]]
    ax_tau.bar(x + i*bar_width, taus, width=bar_width,
               color=colors[model], alpha=0.6)
ax_tau.set_ylabel("Tau")
ax_tau.grid(True)
alpha=0.5
fwd  = lambda y: np.power(y, alpha)
inv  = lambda y: np.power(y, 1.0/alpha)
ax_tau.set_yscale("function", functions=(fwd, inv))

# --- Shared x-ticks (centered for all subplots) ---
for ax in axes:
    ax.set_xticks(x_center)
    ax.set_xticklabels(policies)

axes[-1].set_xlabel("Policy")

# --- Legend: Only 4 models ---
legend_handles = [Line2D([0], [0], color=colors[m], lw=2, label=m) for m in models]
fig.legend(legend_handles, models,
           loc="lower center", bbox_to_anchor=(0.5, -0.05),
           ncol=5, fontsize=14, frameon=True)
fig.tight_layout(rect=[0, 0.0, 1, 1], h_pad=0.5)
#plt.show()
plt.savefig(saveFilename, bbox_inches="tight")  #