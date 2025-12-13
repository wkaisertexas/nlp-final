
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from api.server import Model, ChatInput, make_chat_response, SUPPORTED_MODELS
from random_arxiv_math_cs import CATEGORIES

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def main():
    samples_dir = Path("samples")
    results_dir = Path("results/categories")
    
    # Data collection for plotting
    stats = []

    # Iterate through categories from the imported list
    for category in CATEGORIES:
        cat_samples_dir = samples_dir / category.name
        if not cat_samples_dir.exists():
            print(f"Skipping {category.name}, no samples found.")
            continue
            
        cat_results_dir = results_dir / category.name
        ensure_dir(cat_results_dir)

        print(f"Processing category: {category.name}")
        
        # We will use the first supported model for this task as implied by the prompt "open-source models as defined...". 
        # The prompt says "runs them through the open-source models", plural, but usually comparisons are per model. 
        # For simplicity and clarity in the chart, let's run all supported models.
        
        # Load all models first to avoid reloading per sample? 
        # Or load one by one if memory is an issue. Let's load one by one.
        
        for model_name in SUPPORTED_MODELS:
            print(f"  Loading model: {model_name}")
            # Ensure model is strictly loaded (the server.py logic lazily loads)
            # We treat the server logic as a library function here.
            
            # Prepare system prompts: Baseline (empty) vs Category Description
            # The API supports a list of system prompts and returns a list of entropies.
            # entropy[0] is always base (no system prompt).
            # entropy[1...] corresponds to the system prompts provided.
            
            system_prompts = [category.description]
            
            files = list(cat_samples_dir.glob("*.json"))
            for file_path in tqdm(files, desc=f"    {model_name}"):
                with open(file_path, 'r') as f:
                    sample = json.load(f)
                
                abstract = sample.get("abstract", "")
                if not abstract:
                    continue

                chat_input = ChatInput(
                    system_prompts=system_prompts,
                    prompt=abstract,
                    model=model_name
                )
                
                # Run inference
                response = make_chat_response(chat_input)
                
                # response.cross_entropies is [base_loss, sys_prompt_1_loss, ...]
                base_entropy = response.cross_entropies[0]
                desc_entropy = response.cross_entropies[1]
                
                # Save result
                result_filename = file_path.name # e.g., <arxiv_id>-<id>.json
                out_path = cat_results_dir / result_filename
                
                # Note: If running multiple models, we might overwrite or need to merge.
                # The requirement says: results/categories/<category_id>/<arxiv_id>-<id>.json
                # It doesn't specify splitting by model. Let's append if file exists or structure it.
                # Simpler: structure the JSON to hold model results.
                
                output_data = {
                    "arxiv_id": sample.get("arxiv_id"),
                    "category": category.name,
                    "models": {}
                }
                
                if out_path.exists():
                    with open(out_path, 'r') as f_out:
                         output_data = json.load(f_out)
                
                output_data["models"][model_name] = {
                    "base_entropy": base_entropy,
                    "description_entropy": desc_entropy,
                    "description_used": category.description
                }
                
                with open(out_path, 'w') as f_out:
                    json.dump(output_data, f_out, indent=2)
                
                stats.append({
                    "category": category.name,
                    "category_desc": category.description,
                    "model": model_name,
                    "base_entropy": base_entropy,
                    "desc_entropy": desc_entropy
                })

    # Generate Chart
    if not stats:
        print("No stats collected.")
        return

    df = pd.DataFrame(stats)
    
    # Calculate means per category and model
    # We want to compare Base vs Description for each Category.
    # If multiple models, maybe average across models or facet. 
    # Let's do a chart per model or average it if reasonable. 
    # Usually entropies vary by model, so separating is better.
    
    models_found = df['model'].unique()
    
    for m in models_found:
        model_df = df[df['model'] == m]
        
        # Group by category
        grouped = model_df.groupby('category')[['base_entropy', 'desc_entropy']].mean()
        
        # Plot
        ax = grouped.plot(kind='bar', figsize=(10, 6))
        plt.title(f"Average Entropy per Token by Category ({m})")
        plt.ylabel("Cross Entropy (Lower is Better)")
        plt.xlabel("Category")
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        safe_model_name = m.replace("/", "_")
        plt.savefig(f"entropy_chart_{safe_model_name}.png")
        print(f"Saved chart to entropy_chart_{safe_model_name}.png")

if __name__ == "__main__":
    main()
