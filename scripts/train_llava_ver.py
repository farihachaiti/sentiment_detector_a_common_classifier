import torch
import pandas as pd
from datasets import load_dataset
import os
import requests
from PIL import Image
from io import BytesIO
import argparse
import logging
import os
import random
import sys
from datasetComplaint import LLaVAComplaintDataset
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration, AutoTokenizer, LlavaOnevisionForConditionalGeneration
import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
from sklearn.model_selection import train_test_split
from evaluate import load as load_metric
from peft import LoraConfig, get_peft_model, TaskType
from transformers import DefaultDataCollator
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
from tqdm import tqdm
from transformers import TrainerCallback
import json
import matplotlib.pyplot as plt
from datetime import datetime
from accelerate import init_empty_weights, load_checkpoint_and_dispatch
from scripts.functions import clean_text
load_dotenv()

# Set CUDA memory management
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,expandable_segments:True"
torch.cuda.empty_cache()
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# Simplified 8-bit config
quantization_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_skip_modules=["visual_encoder"]  # Skip quantizing visual encoder
)

df = pd.read_csv("dataset/ver_generation.csv")
df["text"] = df["Review"].apply(clean_text)

df["review_id"] = df["Title"].apply(clean_text)
df["label"] = df["Complaint"]
df["regenerated_review"] = df["ver"].apply(clean_text)

def get_valid_image_paths(urls_str):
    if not urls_str or pd.isna(urls_str):
        return []
    
    # Split multiple URLs and process each one, take max 3 images
    urls = [url.strip() for url in urls_str.split(';') if url.strip()][:3]
    valid_paths = []
    
    for url in urls:
        # Extract filename from URL (everything after last '/')
        filename = url.split('/')[-1].strip()
        if not filename:
            continue
            
        # Construct potential local path
        local_path = os.path.join('dataset', 'Images', filename)
        if os.path.exists(local_path):
            valid_paths.append(local_path)
            
    return valid_paths   # Return empty list if no valid paths

# Get valid image paths for each row
df["image_paths"] = df["Image_urls"].apply(get_valid_image_paths)

os.makedirs("images", exist_ok=True)
os.makedirs("result", exist_ok=True)




train_df, validation_df = train_test_split(df, test_size=0.2, random_state=42)

# Preview the data
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

processor = AutoProcessor.from_pretrained(
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    max_length=128  # or 256
)
# First load the model without quantization to check compatibility
model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    low_cpu_mem_usage=True,
    device_map="auto"
)

# Then apply quantization if needed
if torch.cuda.is_available():
    try:
        from accelerate import init_empty_weights
        with init_empty_weights():
            model = LlavaOnevisionForConditionalGeneration.from_pretrained(
                "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
                quantization_config=quantization_config,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                device_map="auto"
            )
    except Exception as e:
        print(f"Warning: Could not load with 8-bit quantization: {e}")
        print("Falling back to FP16 without quantization")
# Configure model for memory efficiency
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
# use_return_dict is handled automatically by the model

# Optimized LoRA configuration
lora_config = LoraConfig(
    r=2,  # Further reduced from 4 to 2
    lora_alpha=8,  # Reduced from 16 to 8
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # Print trainable vs total parameters

model.to(device)
torch.cuda.empty_cache()
tokenizer = AutoTokenizer.from_pretrained("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", use_fast=True)

train_dataset = LLaVAComplaintDataset(
    df=train_df,
    image_root="images/",
    processor=processor,
    size=224,
)

eval_dataset = LLaVAComplaintDataset(
    df=validation_df,
    image_root="images/",
    processor=processor,
    size=224,
)



'''test_dataset = LLaVAComplaintDataset(
    df=test_df,
    image_root="images/",
    processor=processor,
    size=224,
)'''

output_dir = "models/ver_generator_model2/"
torch.cuda.empty_cache()

# Define optimized training arguments
training_args = TrainingArguments(
    output_dir=output_dir,
    overwrite_output_dir=True if get_last_checkpoint(output_dir) is not None else False,
    num_train_epochs=1,
    warmup_ratio=0.1,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    optim="adamw_torch",  # Changed from paged_adamw_8bit for stability
    gradient_checkpointing=True,
    save_total_limit=1,
    logging_steps=10,
    save_strategy="steps",
    save_steps=100,
    eval_strategy="steps",      # fixed name
    eval_steps=100,
    learning_rate=1e-5,  # Reduced learning rate
    weight_decay=0.01,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=1,  # Reduced to 1 for stability
    eval_accumulation_steps=1,
    max_grad_norm=0.5,  # Increased for stability
    dataloader_pin_memory=False,  # Set to False to avoid memory issues
    remove_unused_columns=False,  # Must be False for VLMs
    ddp_find_unused_parameters=False,
    dataloader_num_workers=0,  # Set to 0 to avoid multiprocessing issues
    report_to="none",
    torch_compile=False,
    load_best_model_at_end=True,
    metric_for_best_model="loss",
    greater_is_better=False,
    group_by_length=True,  # Group similar length sequences together
    length_column_name="input_ids"  # For sequence length grouping
)

# Remove accuracy metric loading and computation
# Remove complaint ratio and classification metrics
# Only keep loss reporting and (optionally) sample output printing

# Remove metric = load_metric("accuracy") and compute_metrics
# Remove metric_for_best_model="accuracy" from TrainingArguments if present

# For most Hugging Face models, this works:
data_collator = DefaultDataCollator()

# For multi-modal, you may need:
def multimodal_data_collator(features):
    # Process in smaller chunks to reduce peak memory usage
    batch = {}
    
    # Process pixel values with memory optimization
    if "pixel_values" in features[0]:
        pixel_values = []
        for f in features:
            if f["pixel_values"] is not None:
                pixel_values.append(f["pixel_values"])
        if pixel_values:
            batch["pixel_values"] = torch.stack(pixel_values)
    
    # Process other fields
    other_fields = {}
    for key in features[0].keys():
        if key != "pixel_values" and key != "image_sizes":
            other_fields[key] = [f[key] for f in features]
    
    # Use tokenizer's padding
    if other_fields:
        batch.update(tokenizer.pad(
            other_fields,
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=8,  # Optimize for tensor cores
            return_attention_mask=True
        ))
    
    # Process image sizes if present
    if "image_sizes" in features[0] and features[0]["image_sizes"] is not None:
        batch["image_sizes"] = torch.stack([f["image_sizes"] for f in features])
    
    return batch
torch.cuda.empty_cache()
# create Trainer instance
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=multimodal_data_collator,
)

def compute_loss(model, inputs, return_outputs=False, **kwargs):
    print("Model training mode:", model.training)
    outputs = model(**inputs)
    loss = outputs.loss
    loss.requires_grad = True
    print("Loss requires_grad:", loss.requires_grad)
    return (loss, outputs) if return_outputs else loss

trainer.compute_loss = compute_loss
# Add this callback to your Trainer
class MemoryCleanupCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def on_epoch_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_train_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

trainer.add_callback(MemoryCleanupCallback())
torch.cuda.empty_cache()
# train model
trainer.train()

trainer.evaluate(eval_dataset=test_dataset)

# Generate comprehensive evaluation report

# Saves the model to s3 uses os.environ["SM_MODEL_DIR"] to make sure checkpointing works
trainer.save_model(output_dir)
processor.save_pretrained(output_dir)

trainable = [n for n, p in model.named_parameters() if p.requires_grad]
print("Trainable parameters:", trainable)

# After evaluation, print or save a few sample outputs for qualitative review
'''sample_outputs_path = os.path.join(output_dir, "sample_rewrites.txt")
with open(sample_outputs_path, "w") as f:
    for i in range(5):  # Save 5 sample outputs
        sample = test_dataset[i]
        input_ids = sample["input_ids"].unsqueeze(0).to(device)
        pixel_values = sample["pixel_values"].unsqueeze(0).to(device)
        image_sizes = sample["image_sizes"].unsqueeze(0).to(device)
        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                max_new_tokens=128
            )
        generated = tokenizer.decode(output[0], skip_special_tokens=True)
        f.write(f"Sample {i+1} rewritten review:\n{generated}\n{'-'*40}\n")
        print(f"Sample {i+1} rewritten review:\n{generated}\n{'-'*40}")'''