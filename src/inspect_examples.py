import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk
import numpy as np

class ModifiedLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        self.temperature = 1.0

    def forward(self, input):
        mean = input.mean(dim=-1, keepdim=True)
        var = input.var(dim=-1, keepdim=True, unbiased=False)
        scaled_var = var * self.temperature
        input_norm = (input - mean) / torch.sqrt(scaled_var + self.eps)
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

model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)
replace_layernorm(model)

prompt = "Concepts: dog, catch, frisbee -> Sentence: "
inputs = tokenizer(prompt, return_tensors="pt")

for temp in [0.95, 1.0, 1.05]:
    set_temperature(model, temp)
    torch.manual_seed(42)
    outputs = model.generate(**inputs, max_new_tokens=20, do_sample=True, top_p=0.9, temperature=0.8, pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"T={temp}:\n{text}\n")
