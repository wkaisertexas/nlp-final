
import os
import json
import numpy as np
from scipy import stats
from collections import defaultdict
from pathlib import Path

def main():
    results_dir = Path("results/categories")
    model_data = defaultdict(list)

    if not results_dir.exists():
        print(f"Directory not found: {results_dir}")
        return

    # Walk through all json files
    print("Loading data...")
    file_count = 0
    for file_path in results_dir.rglob("*.json"):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                
            models = data.get("models", {})
            for model_name, metrics in models.items():
                base = metrics.get("base_entropy")
                desc = metrics.get("description_entropy")
                
                # Check for None explicitly or ensure they are floats
                if isinstance(base, (int, float)) and isinstance(desc, (int, float)):
                    model_data[model_name].append((base, desc))
            file_count += 1
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    print(f"Processed {file_count} files.")
    print(f"Found data for {len(model_data)} models.")

    for model_name, pairs in model_data.items():
        print(f"\n" + "="*50)
        print(f"Analysis for model: {model_name}")
        n = len(pairs)
        print(f"  Sample size: {n}")
        
        if n < 2:
            print("  Not enough data for statistical test.")
            continue
            
        pairs = np.array(pairs)
        base = pairs[:, 0]
        desc = pairs[:, 1]
        # Difference: Positive means Entropy Decreased (Improvement)
        diffs = base - desc 
        
        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs, ddof=1)
        se_diff = std_diff / np.sqrt(n)
        
        # Paired t-test
        # Null hypothesis: mean difference is 0
        # Alternative hypothesis (one-sided): mean difference > 0 (reduction)
        t_stat, p_val_2sided = stats.ttest_rel(base, desc)
        
        # If t_stat is positive, it means base > desc (reduction).
        # For one-sided p-value:
        if t_stat > 0:
            p_val_1sided = p_val_2sided / 2
        else:
            p_val_1sided = 1.0 - (p_val_2sided / 2)
        
        print(f"  Mean reduction in entropy: {mean_diff:.6f}")
        print(f"  Standard error: {se_diff:.6f}")
        print(f"  T-statistic: {t_stat:.6f}")
        print(f"  P-value (one-sided, expecting reduction): {p_val_1sided:.6e}")
        
        alpha = 0.05
        if p_val_1sided < alpha:
            print(f"  Result: Statistically significant reduction (p < {alpha}).")
        else:
            print(f"  Result: No statistically significant reduction (p >= {alpha}).")
            
        # 95% Confidence Interval for the mean difference
        if hasattr(stats, 't'):
             ci_lower, ci_upper = stats.t.interval(0.95, df=n-1, loc=mean_diff, scale=se_diff)
        else:
            # Fallback if strict scipy not fully loaded, though unlikely
            # approx 1.96 for large N, but using t-dist is better
            crit_val = stats.t.ppf(0.975, df=n-1)
            ci_lower = mean_diff - crit_val * se_diff
            ci_upper = mean_diff + crit_val * se_diff
            
        print(f"  95% Confidence Interval for reduction: ({ci_lower:.6f}, {ci_upper:.6f})")

if __name__ == "__main__":
    main()
