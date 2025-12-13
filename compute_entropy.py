
import json
import os
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import torch
import torch.multiprocessing as mp
from api.server import Model, ChatInput, make_chat_response, SUPPORTED_MODELS
from random_arxiv_math_cs import CATEGORIES

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def process_chunk(gpu_id, tasks, model_name):
    """
    Worker function to process a chunk of files on a specific GPU.
    tasks: list of (category, file_path) tuples
    """
    # Set the device for this process
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        
    print(f"Process on GPU {gpu_id} started with {len(tasks)} tasks.")
    
    local_stats = []
    
    # We loop through tasks. Using tqdm might be tricky with multiple processes, 
    # but we can print progress or just run silent.
    for category, file_path in tasks:
        # Re-resolve paths if pickling works cleanly, they should be fine.
        
        # Prepare result directory
        results_dir = Path("results/categories")
        cat_results_dir = results_dir / category.name
        ensure_dir(cat_results_dir)
        
        try:
            with open(file_path, 'r') as f:
                sample = json.load(f)
            
            abstract = sample.get("abstract", "")
            if not abstract:
                continue

            system_prompts = [category.description]

            chat_input = ChatInput(
                system_prompts=system_prompts,
                prompt=abstract,
                model=model_name
            )
            
            # Run inference
            # make_chat_response internally calls Model.from_name which uses the default device.
            # But we want to ensure it uses the GPU we set.
            # Since Model.from_name uses AutoModelForCausalLM.from_pretrained coupled with .to("cuda"),
            # and we set the default device via set_device, it should theoretically work if .to("cuda") respects the current device index.
            # Actually .to("cuda") goes to current device.
            
            response = make_chat_response(chat_input)
            
            base_entropy = response.cross_entropies[0]
            desc_entropy = response.cross_entropies[1]
            
            # Save result
            result_filename = file_path.name
            out_path = cat_results_dir / result_filename
            
            output_data = {
                "arxiv_id": sample.get("arxiv_id"),
                "category": category.name,
                "models": {}
            }
            
            # Use a lock if writing to same file? 
            # Files are unique per sample (<arxiv_id>-<id>.json), so minimal collision risk 
            # unless different models run at the exact same time on the exact same file 
            # (which we avoid by looping models sequentially).
            
            if out_path.exists():
                try:
                    with open(out_path, 'r') as f_out:
                        output_data = json.load(f_out)
                except Exception:
                    # corrupted file or empty
                    pass
            
            output_data["models"][model_name] = {
                "base_entropy": base_entropy,
                "description_entropy": desc_entropy,
                "description_used": category.description
            }
            
            with open(out_path, 'w') as f_out:
                json.dump(output_data, f_out, indent=2)
            
            local_stats.append({
                "category": category.name,
                "category_desc": category.description,
                "model": model_name,
                "base_entropy": base_entropy,
                "desc_entropy": desc_entropy
            })
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue

    return local_stats

def main():
    samples_dir = Path("samples")
    
    # Check for GPUs
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("No GPUs found. Running in single-process mode (CPU).")
        num_gpus = 1
        device_ids = [None] # None means CPU or default
    else:
        print(f"Found {num_gpus} GPUs. Using multiprocessing.")
        device_ids = list(range(num_gpus))
        mp.set_start_method('spawn', force=True)

    # Determine global rank and world size for distributed execution across nodes
    try:
        rank = int(os.environ.get("SLURM_PROCID", 0))
        world_size = int(os.environ.get("SLURM_NTASKS", 1))
    except ValueError:
        rank = 0
        world_size = 1
        
    print(f"Node {rank}/{world_size}: Started.")

    all_stats = []

    for model_name in SUPPORTED_MODELS:
        print(f"Node {rank}: Processing model: {model_name}")
        
        # Collect all tasks
        all_tasks = []
        for category in CATEGORIES:
            cat_samples_dir = samples_dir / category.name
            if not cat_samples_dir.exists():
                continue
            files = list(cat_samples_dir.glob("*.json"))
            for f in files:
                all_tasks.append((category, f))
        
        if not all_tasks:
            print(f"Node {rank}: No tasks found.")
            continue
            
        # Deterministic sort to ensure all nodes agree on order
        all_tasks.sort(key=lambda x: str(x[1]))
        
        # Split tasks across nodes
        my_tasks = all_tasks[rank::world_size]
        print(f"Node {rank}: Processing {len(my_tasks)} tasks out of {len(all_tasks)} total.")
        
        if not my_tasks:
             continue

        # Distribute tasks among local GPUs
        # If running on CPU (device_id is None), run serially or single worker
        if device_ids[0] is None:
             chunk_results = process_chunk(None, my_tasks, model_name)
             all_stats.extend(chunk_results)
        else:
            chunk_size = (len(my_tasks) + num_gpus - 1) // num_gpus
            chunks = [my_tasks[i:i + chunk_size] for i in range(0, len(my_tasks), chunk_size)]
            
            with mp.Pool(processes=len(device_ids)) as pool:
                args = []
                for i, chunk in enumerate(chunks):
                    if i < len(device_ids):
                         args.append((device_ids[i], chunk, model_name))
                
                results = pool.starmap(process_chunk, args)
                
                for res in results:
                    all_stats.extend(res)

    # Generate Chart - Only Rank 0 should probably generate the chart, but stats are split.
    # Merging stats across nodes is hard without a shared backend or file.
    # The requirement is likely to just run the computation. 
    # Each node saves JSONs independently, which is the "real" result.
    # The chart logic here only sees local stats.
    # We can skip chart generation or just let each node generate a partial chart (not useful).
    # Let's just save results and skip chart if not rank 0? 
    # Or just let it run, it doesn't hurt.
    
    if not all_stats:
        print(f"Node {rank}: No stats collected.")
        return

    # Optional: Save local stats to a CSV/JSON to be merged later?
    # For now, we leave the chart generation as is (local only).


    df = pd.DataFrame(all_stats)
    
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
