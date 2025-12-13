
import os
import json
import numpy as np
from scipy import stats
from collections import defaultdict
from pathlib import Path
import pandas as pd

def main():
    results_dir = Path("results/categories")
    model_data = defaultdict(list)
    category_data = defaultdict(lambda: defaultdict(list))
    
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
                
            category = file_path.parent.name
            models = data.get("models", {})
            for model_name, metrics in models.items():
                base = metrics.get("base_entropy")
                desc = metrics.get("description_entropy")
                
                # Check for None explicitly or ensure they are floats
                if isinstance(base, (int, float)) and isinstance(desc, (int, float)):
                    model_data[model_name].append((base, desc))
                    category_data[category][model_name].append((base, desc))
            file_count += 1
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    print(f"Processed {file_count} files.")
    print(f"Found data for {len(model_data)} models globally.")

    print("\n" + "="*80)
    print("GLOBAL ANALYSIS")
    print("="*80)
    global_results = perform_analysis(model_data)
    print_results(global_results)
    
    # Export Global Results
    df_global = pd.DataFrame(global_results)
    global_tex_path = Path("results/global-t-tests.tex")
    df_global.to_latex(global_tex_path, index=False, float_format="%.6f", caption="Global Paired T-Test Results", label="tab:global_ttest")
    print(f"\nExported global results to {global_tex_path}")

    print("\n" + "="*80)
    print("PER-CATEGORY ANALYSIS")
    print("="*80)
    
    all_category_results = []
    # Sort categories for consistent output
    for category in sorted(category_data.keys()):
        print(f"\nExample Category: {category}")
        print("-" * 40)
        cat_results = perform_analysis(category_data[category])
        print_results(cat_results)
        
        # Add category field to each result
        for res in cat_results:
            res['Category'] = category
            all_category_results.append(res)
            
    # Export Per-Category Results
    df_categories = pd.DataFrame(all_category_results)
    # Reorder columns to put Category first
    cols = ['Category'] + [c for c in df_categories.columns if c != 'Category']
    df_categories = df_categories[cols]
    
    cat_tex_path = Path("results/per-category-t-tests.tex")
    df_categories.to_latex(cat_tex_path, index=False, float_format="%.6f", caption="Per-Category Paired T-Test Results", label="tab:category_ttest")
    print(f"\nExported per-category results to {cat_tex_path}")

def perform_analysis(data_dict):
    results = []
    for model_name, pairs in data_dict.items():
        n = len(pairs)
        
        if n < 2:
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
            
        # 95% Confidence Interval for the mean difference
        if hasattr(stats, 't'):
             ci_lower, ci_upper = stats.t.interval(0.95, df=n-1, loc=mean_diff, scale=se_diff)
        else:
            # Fallback if strict scipy not fully loaded, though unlikely
            # approx 1.96 for large N, but using t-dist is better
            crit_val = stats.t.ppf(0.975, df=n-1)
            ci_lower = mean_diff - crit_val * se_diff
            ci_upper = mean_diff + crit_val * se_diff

        results.append({
            "Model": model_name,
            "N": n,
            "Mean Reduction": mean_diff,
            "SE": se_diff,
            "T-Stat": t_stat,
            "P-Value": p_val_1sided,
            "CI Lower": ci_lower,
            "CI Upper": ci_upper,
            "Significant": p_val_1sided < 0.05
        })
    return results

def print_results(results):
    for res in results:
        print(f"\nAnalysis for model: {res['Model']}")
        print(f"  Sample size: {res['N']}")
        print(f"  Mean reduction in entropy: {res['Mean Reduction']:.6f}")
        print(f"  Standard error: {res['SE']:.6f}")
        print(f"  T-statistic: {res['T-Stat']:.6f}")
        print(f"  P-value (one-sided, expecting reduction): {res['P-Value']:.6e}")
        
        if res['Significant']:
            print(f"  Result: Statistically significant reduction (p < 0.05).")
        else:
            print(f"  Result: No statistically significant reduction (p >= 0.05).")
            
        print(f"  95% Confidence Interval for reduction: ({res['CI Lower']:.6f}, {res['CI Upper']:.6f})")

if __name__ == "__main__":
    main()
