import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk
import numpy as np
import json
import os
import collections

# Custom LayerNorm to inject temperature to variance
class ModifiedLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        self.temperature = 1.0
        self.record_variance = False
        self.pre_var = []
        self.post_var = []

    def forward(self, input):
        mean = input.mean(dim=-1, keepdim=True)
        var = input.var(dim=-1, keepdim=True, unbiased=False)
        
        if self.record_variance:
            self.pre_var.append(var.detach().cpu().mean().item())
            
        scaled_var = var * self.temperature
        input_norm = (input - mean) / torch.sqrt(scaled_var + self.eps)
        
        if self.record_variance:
            post_var = input_norm.var(dim=-1, keepdim=True, unbiased=False)
            self.post_var.append(post_var.detach().cpu().mean().item())
            
        return input_norm * self.weight + self.bias

def replace_layernorm(module, temp=1.0):
    for name, child in module.named_children():
        if isinstance(child, nn.LayerNorm) or child.__class__.__name__ == 'GPT2LayerNorm':
            mod_ln = ModifiedLayerNorm(child.weight.shape, child.eps)
            mod_ln.weight.data = child.weight.data.clone()
            mod_ln.bias.data = child.bias.data.clone()
            mod_ln.temperature = temp
            setattr(module, name, mod_ln)
        else:
            replace_layernorm(child, temp)

def set_temperature(module, temp=1.0):
    for name, child in module.named_children():
        if isinstance(child, ModifiedLayerNorm):
            child.temperature = temp
        else:
            set_temperature(child, temp)

def set_record(module, record=False):
    for name, child in module.named_children():
        if isinstance(child, ModifiedLayerNorm):
            child.record_variance = record
            if record:
                child.pre_var = []
                child.post_var = []
        else:
            set_record(child, record)

def calculate_distinct_n(text, n):
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    ngrams = zip(*[tokens[i:] for i in range(n)])
    ngrams = [' '.join(ngram) for ngram in ngrams]
    unique_ngrams = set(ngrams)
    return len(unique_ngrams) / len(ngrams)

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    os.makedirs('results', exist_ok=True)
    
    print("Loading model and tokenizer...")
    model_name = "distilgpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    print("Replacing LayerNorm modules...")
    replace_layernorm(model)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model.to(device)
    
    print("Loading dataset...")
    # Load common_gen
    try:
        ds = load_from_disk('datasets/common_gen_sample')
        samples = ds['concepts'][:50] # Take first 50 concepts
    except Exception as e:
        print(f"Failed to load common_gen_sample, falling back to dummy concepts. Error: {e}")
        samples = [["dog", "catch", "frisbee"], ["apple", "tree", "boy"], ["car", "drive", "road"]]
    
    prompts = ["Concepts: " + ", ".join(c) + " -> Sentence: " for c in samples]
    
    # ---------------------------
    # Experiment 1: Measure Variance
    # ---------------------------
    print("\n--- Experiment 1: Representation Variance ---")
    set_temperature(model, 1.0)
    set_record(model, True)
    
    for prompt in prompts[:10]:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            model(**inputs)
            
    # Collect vars
    pre_vars = []
    post_vars = []
    for name, module in model.named_modules():
        if isinstance(module, ModifiedLayerNorm):
            if len(module.pre_var) > 0:
                pre_vars.append(np.mean(module.pre_var))
                post_vars.append(np.mean(module.post_var))
    
    print(f"Average Pre-LN Variance: {np.mean(pre_vars):.4f}")
    print(f"Average Post-LN Variance: {np.mean(post_vars):.4f}")
    
    exp1_results = {
        "pre_ln_var": float(np.mean(pre_vars)),
        "post_ln_var": float(np.mean(post_vars))
    }
    
    # ---------------------------
    # Experiment 2: Temperature Intervention
    # ---------------------------
    print("\n--- Experiment 2: LayerNorm Temperature Scaling ---")
    set_record(model, False)
    
    temperatures = [0.95, 1.0, 1.05]
    results = collections.defaultdict(list)
    
    for temp in temperatures:
        print(f"Running generation for T={temp}...")
        set_temperature(model, temp)
        
        dist1_list, dist2_list, dist3_list = [], [], []
        
        for prompt in prompts[:20]: # Run on 20 prompts to save time
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=30,
                    do_sample=True,
                    top_p=0.9,
                    temperature=0.8,
                    pad_token_id=tokenizer.eos_token_id
                )
            generated_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            
            dist1_list.append(calculate_distinct_n(generated_text, 1))
            dist2_list.append(calculate_distinct_n(generated_text, 2))
            dist3_list.append(calculate_distinct_n(generated_text, 3))
            
        results[temp] = {
            "distinct_1": np.mean(dist1_list),
            "distinct_2": np.mean(dist2_list),
            "distinct_3": np.mean(dist3_list)
        }
        print(f"T={temp} -> Dist-1: {results[temp]['distinct_1']:.4f}, Dist-2: {results[temp]['distinct_2']:.4f}")
        
    final_output = {
        "experiment1": exp1_results,
        "experiment2": dict(results)
    }
    
    with open('results/metrics.json', 'w') as f:
        json.dump(final_output, f, indent=2)
    print("Experiments completed. Results saved to results/metrics.json.")

if __name__ == "__main__":
    main()
