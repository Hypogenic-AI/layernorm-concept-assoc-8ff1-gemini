import json
import matplotlib.pyplot as plt
import numpy as np
import os

def main():
    with open('results/metrics.json', 'r') as f:
        data = json.load(f)
    
    exp1 = data['experiment1']
    exp2 = data['experiment2']
    
    os.makedirs('figures', exist_ok=True)
    
    # Plot Experiment 1: Variance Compression
    labels = ['Pre-LayerNorm', 'Post-LayerNorm']
    values = [exp1['pre_ln_var'], exp1['post_ln_var']]
    
    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=['#1f77b4', '#ff7f0e'])
    plt.yscale('log')
    plt.title('Representation Variance Compression by LayerNorm')
    plt.ylabel('Variance (Log Scale)')
    for i, v in enumerate(values):
        plt.text(i, v, f'{v:.2f}', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('figures/variance_compression.png')
    plt.close()
    
    # Plot Experiment 2: Lexical Diversity
    temps = sorted(exp2.keys())
    dist1 = [exp2[t]['distinct_1'] for t in temps]
    dist2 = [exp2[t]['distinct_2'] for t in temps]
    
    x = np.arange(len(temps))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, dist1, width, label='Distinct-1')
    rects2 = ax.bar(x + width/2, dist2, width, label='Distinct-2')
    
    ax.set_ylabel('Diversity Score (Ratio of Unique N-grams)')
    ax.set_title('Lexical Diversity vs. LayerNorm Scaling Temperature')
    ax.set_xticks(x)
    ax.set_xticklabels([f'T={t}' for t in temps])
    ax.legend()
    
    # Add values on top of bars
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')
                    
    plt.tight_layout()
    plt.savefig('figures/lexical_diversity.png')
    plt.close()
    
    print("Analysis complete. Figures saved to figures/.")

if __name__ == "__main__":
    main()
