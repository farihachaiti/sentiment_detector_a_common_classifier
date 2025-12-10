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
from datasetComplaint2 import LLaVAComplaintDataset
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
from peft import prepare_model_for_kbit_training
load_dotenv()

# Set CUDA memory management
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
torch.cuda.empty_cache()
device = "cuda:0" if torch.cuda.is_available() else "cpu"
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,  # Use bfloat16 for better memory efficiency
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True  # Offload some operations to CPU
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
    filename = urls[0].split('/')[-1].strip()
    local_path = os.path.join('dataset', 'Images', filename)
    valid_paths = None
    if os.path.exists(local_path):
        valid_paths = local_path
    '''for url in urls:
        # Extract filename from URL (everything after last '/')
        filename = url.split('/')[-1].strip()
        if not filename:
            continue
            
        # Construct potential local path
        local_path = os.path.join('dataset', 'Images', filename)
        if os.path.exists(local_path):
            valid_paths.append(local_path)'''
            
    return valid_paths   # Return empty list if no valid paths

# Get valid image paths for each row
df["image_paths"] = df["Image_urls"].apply(get_valid_image_paths)
# Drop rows where image_paths is NaN or empty string
df = df[df["image_paths"].notna() & (df["image_paths"].str.strip() != "")]

os.makedirs("images", exist_ok=True)
os.makedirs("result", exist_ok=True)




train_df, validation_df = train_test_split(df, test_size=0.2, random_state=42)
# Preview the data
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

processor = AutoProcessor.from_pretrained(
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    max_length=128  # or 256
)
model  = LlavaOnevisionForConditionalGeneration.from_pretrained(
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    quantization_config=quantization_config,
    torch_dtype="auto",
    low_cpu_mem_usage=True,
    device_map="auto",  # <--- add this
)
model.config.use_cache = False  # Add this after model loading
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)
# Reduce LoRA parameters to save memory
lora_config = LoraConfig(
    r=2,  # Further reduce rank to 2
    lora_alpha=8,  # Reduce alpha proportionally
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    fan_in_fan_out=True  # Enable for better memory efficiency
)
model = get_peft_model(model, lora_config)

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



output_dir="models/ver_generator_model/"
torch.cuda.empty_cache()
# define training args
training_args = TrainingArguments(
    output_dir=output_dir,
    overwrite_output_dir=True if get_last_checkpoint(output_dir) is not None else False,
    num_train_epochs=1,
    warmup_ratio=0.1,  # Use ratio instead of fixed steps
    fp16=False,  # Disable fp16 when using bfloat16
    bf16=torch.cuda.is_bf16_supported(),  # Prefer bfloat16 if available
    optim="paged_adamw_8bit",
    gradient_checkpointing=True,  # Already enabled
    gradient_checkpointing_kwargs={"use_reentrant": False},  # More memory efficient
    save_total_limit=1,
    logging_dir="logs/",
    learning_rate=1e-5,  # Reduced learning rate
    weight_decay=0.01,
    disable_tqdm=False,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,  # Increased for better memory efficiency
    eval_accumulation_steps=1,
    torch_empty_cache_steps=10,  # Clear cache less frequently
    max_grad_norm=1.0,  # Slightly higher gradient clipping
    dataloader_pin_memory=False,
    remove_unused_columns=True,  # Enable to save memory
    ddp_find_unused_parameters=False,
    dataloader_num_workers=0,
    report_to=[],  # Disable any logging integrations if not needed
    logging_steps=10,  # Log less frequently
    save_steps=100,  # Save checkpoints less frequently
    eval_steps=100,  # Evaluate less frequently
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
    #print(len(features))
    pixel_values = torch.stack([f["pixel_values"] for f in features])  # stack, not list
    labels = torch.stack([f["labels"] for f in features])
    image_sizes = torch.stack([f["image_sizes"] for f in features])
    
    # The model expects image_sizes to have shape [batch_size, num_images, 2]
    # If we have [batch_size, 1, 2], that's correct for single images
    # If we have [batch_size, 2], we need to add a dimension to get [batch_size, 1, 2]
   
    batch = tokenizer.pad(
        [{k: v for k, v in f.items() if k not in ["pixel_values", "labels", "image_sizes"]} for f in features],
        padding=True,
        return_tensors="pt"
    )
    #print(image_sizes.shape)
    batch["pixel_values"] = pixel_values
    batch["image_sizes"] = image_sizes
    batch["labels"] = labels
    #print(batch["image_sizes"].shape) 
    #print('nyyyyyyyyyyy')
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
    print(outputs.loss, outputs.loss.requires_grad, outputs.loss.grad_fn)
    print("Loss requires_grad:", loss.requires_grad)
    print("Loss:", loss.item())
    return (loss, outputs) if return_outputs else loss

#trainer.compute_loss = compute_loss
# Add this callback to your Trainer
class MemoryCleanupCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()

trainer.add_callback(MemoryCleanupCallback())
class LossCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            print(f"Step {state.global_step} | Loss: {logs['loss']}")
trainer.add_callback(LossCallback())

torch.cuda.empty_cache()
# train model
train_metrics = trainer.train()
print(train_metrics)
with torch.no_grad():
    eval_metrics = trainer.evaluate()
    print(eval_metrics)
#trainer.evaluate(eval_dataset=test_dataset)

# Generate comprehensive evaluation report

# Saves the model to s3 uses os.environ["SM_MODEL_DIR"] to make sure checkpointing works
trainer.save_model(output_dir)
processor.save_pretrained(output_dir)

