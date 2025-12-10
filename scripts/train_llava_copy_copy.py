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
import transformers
from sklearn.metrics import classification_report
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline
from IPython.display import Image, display
from langchain_core.runnables.graph import CurveStyle, MermaidDrawMethod, NodeStyles
from agents.supervisor import SupervisorAgent
from schemas.prompts import SUPERVISOR_PROMPT
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from schemas.role import Role
import os
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import pandas as pd
from scripts.functions import download_image, clean_text, safe_is_valid_image
from langgraph.types import Command
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline
from transformers import BitsAndBytesConfig
import torch


load_dotenv()

# Set CUDA memory management
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
torch.cuda.empty_cache()
device = "cuda:0" if torch.cuda.is_available() else "cpu"
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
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

# Preview the data
processor = AutoProcessor.from_pretrained(
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    max_length=128
)
tokenizer = AutoTokenizer.from_pretrained(
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf", use_fast=True
)



train_df, validation_df = train_test_split(df, test_size=0.2, random_state=42)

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


model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype="auto",
    low_cpu_mem_usage=True
)

model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


# -------------------------
# 2. Apply LoRA
# -------------------------
lora_config = LoraConfig(
    r=4,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
model = get_peft_model(model, lora_config)
print_trainable_parameters(model)
model.train()

# -------------------------
# 4. Collator
# -------------------------
def multimodal_data_collator(features):
    # Stack images properly
    pixel_values = torch.stack([f["pixel_values"].squeeze(0) for f in features])
    labels = torch.stack([f["labels"] for f in features])
    image_sizes = torch.stack([f["image_sizes"] for f in features])

    batch = tokenizer.pad(
        [{k: v for k, v in f.items() if k not in ["pixel_values", "image_sizes"]} for f in features],
        padding=True,
        return_tensors="pt"
    )
    batch["pixel_values"] = pixel_values
    batch["labels"] = labels
    batch["image_sizes"] = image_sizes
    return batch
torch.cuda.empty_cache()
# -------------------------
# 5. Custom compute_loss
# -------------------------
def compute_loss(model, inputs, return_outputs=False, **kwargs):
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    outputs = model(**inputs)
    loss = outputs.loss
    loss.requires_grad = True
    if loss is None:
        raise ValueError("Loss is None. Check that your labels are correctly set and not all pad_token_id.")
    return (loss, outputs) if return_outputs else loss

# -------------------------
# 6. Training arguments
# -------------------------
output_dir="models/ver_generator_model2/"
training_args = TrainingArguments(
    output_dir=output_dir,
    overwrite_output_dir=True if get_last_checkpoint(output_dir) is not None else False,
    num_train_epochs=10,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    warmup_steps=2,
    max_grad_norm=0.5,
    learning_rate=2e-4,
    logging_dir="./logs",
    save_total_limit=1,
    optim="paged_adamw_8bit",
    bf16=torch.cuda.is_bf16_supported(),
    gradient_checkpointing=True,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1
)
torch.cuda.empty_cache()
# -------------------------
# 7. Trainer
# -------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False)
)
#trainer.compute_loss = compute_loss

# -------------------------
# 8. Test forward/backward before training
# -------------------------
'''batch = multimodal_data_collator([train_dataset[0], train_dataset[1]])
batch = {k: v.to(model.device) for k, v in batch.items()}
outputs = model(**batch)
print("Loss grad_fn:", outputs.loss.grad_fn)  # should NOT be None
outputs.loss.backward()  # sanity check'''
class MemoryCleanupCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()

trainer.add_callback(MemoryCleanupCallback())
class LossCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            print(f"Step {state.global_step} | Loss: {logs['loss']}")
trainer.add_callback(LossCallback())
# -------------------------
# 9. Start training
# -------------------------
model.config.use_cache = False
train_metrics = trainer.train()
print(train_metrics)

eval_metrics = trainer.evaluate()
print(eval_metrics)

trainer.save_model(output_dir)
processor.save_pretrained(output_dir)
def process_review(review, index, llm):
    try:

        print(f"\nProcessing review {index + 1} (ID: {review['review_id']})")
        
        # Process all images for this review
        image_paths = []
        if isinstance(review.get("image_paths"), list):
            image_paths = review["image_paths"]
        elif review.get("image_path"):
            image_paths = [os.path.join('images', review["image_path"])]
        
        # Create image descriptions for each image
        image_descriptions = []

        print(review["review_id"])
        initial_state = {
            "messages": [],
            "review_text": review["text"],
            "review_images": image_paths,  # List of all image paths
            "review_id": str(review["review_id"]),
            "image_description": "srgtsrgsgsg",
            "iterator": 0,
            "last_score": 0.0,
            "current_score": 0.0,
            "second_last_score": 0.0,
            "agents": {
                "supervisor": {
                    "history": {
                        "prompt": SystemMessage(content=SUPERVISOR_PROMPT),
                        "name": "supervisor",
                        "role": Role.SUPERVISOR,
                        "tools": [],
                        "messages": []
                    },
                },
            }   
        }

        # Format image paths for the message
        image_info = "\n".join([f"- {os.path.basename(img)}" for img in image_paths]) if image_paths else "No images"
        initial_state["messages"].append(
            HumanMessage(content=f"Detect Complaint or Non-Complaint for the review:\n\n{review['text']}\n\nImages:\n{image_info}")
        )
        
        app = SupervisorAgent(
            config={"configurable": {"thread_id": "1"}}, 
            state=initial_state
        ) 
        app_result = app("supervisor", initial_state, 
                        config={"configurable": {"thread_id": "1"}}, 
                        is_react_agent=True, model=llm)
        # Generate and save graph for the first review only
        if index == 0:
            try:
                graph = app_result.get_graph()
                # Try to generate the graph with a timeout
                graph_bytes = graph.draw_mermaid_png()
                
                with open("agent_flow.png", "wb") as f:
                    f.write(graph_bytes)
                print("Successfully generated agent flow diagram")
                display(Image("agent_flow.png"))
            except Exception as e:
                print(f"Warning: Could not generate Mermaid diagram: {str(e)}")
                print("Continuing without the diagram...")

        if initial_state.get("messages"):
            last = initial_state["messages"][-1]
            if isinstance(last, AIMessage):
                initial_state["messages"].append(
                    HumanMessage(content=last.content, name="handoff_in")
                )
        print("PAUSSSSSSSIIIIIIINGGGGGGG")
        state = app_result.invoke(input=initial_state, config=app.config)
        if state.get("messages"):
            last = state["messages"][-1]
            if isinstance(last, AIMessage):
                # Ensure we have valid content before proceeding
                if last.content is None or not isinstance(last.content, str):
                    print("Warning: Invalid model response, using default message")
                    last.content = "Unable to process this review. Please try again."
                state["messages"].append(
                    HumanMessage(content=last.content, name="handoff_in")
                )
        if "__interrupt__" in state:
            print("Paused at:", state["__interrupt__"])
            
        print("RESUMINGGGGGGGGGGGGGG")

        while "__interrupt__" in state:
            if state.get("messages"):
                last = state["messages"][-1]
                if isinstance(last, AIMessage):
                    # Ensure we have valid content before proceeding
                    if last.content is None or not isinstance(last.content, str):
                        print("Warning: Invalid model response, using default message")
                        last.content = "Unable to process this review. Please try again."
                    state["messages"].append(
                        HumanMessage(content=last.content, name="handoff_in")
                    )
            try:
                state = app_result.invoke(
                    Command(resume=state), 
                    config=app.config
                )
                print("hiiiiiiiiiiiiiiiiii", state["iterator"])
                
                if "__interrupt__" not in state:
                    break         
            except Exception as e:
                print(f"Error during interrupt handling: {e}")
                break
        print("ASTTTTTTTTTTTT", state)      
        # Safely extract content from messages
        CDO = state["complaintDetectorResponse"].content if hasattr(state["complaintDetectorResponse"], 'content') else str(state["complaintDetectorResponse"])
        VER = state["agents"]["ver_generator_agent"]['history']['messages'].content if hasattr(state["agents"]["ver_generator_agent"]['history']['messages'], 'content') else str(state["agents"]["ver_generator_agent"]['history']['messages'])
        image_description = state["image_description"] if isinstance(state["image_description"], str) else str(state["image_description"])

        result = {
            "review_id": review["review_id"],
            "image_url": image_paths,
            "image_description": image_description,
            "review_body": review["text"],
            "regenerated_ver": VER,
            "cdo": CDO,

        }
   
        return result
        
    except Exception as e:
        print(f"Error processing review {index + 1}: {e}")
        return None
# Process each review
validation_df["predicted_label"] = None

os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN")
quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="float16",
        bnb_4bit_use_double_quant=True,
    )
llm = HuggingFacePipeline.from_model_id(
    model_id="microsoft/Phi-3-mini-4k-instruct",
    task="text-generation",
    pipeline_kwargs=dict(
        max_new_tokens=512,
        do_sample=False,
        repetition_penalty=1.03,
        return_full_text=False,
    ),
    model_kwargs={
        "quantization_config": quantization_config,
        "torch_dtype": "auto",
        "low_cpu_mem_usage": True,
        "device_map": "auto"
    },
)
for idx, review in validation_df.iterrows():
    try:
        result = process_review(review, idx, llm)
        if result:
            # Store the original index with the result
            #result['original_index'] = idx
            #results.append(result)
            #print(f"Processed review {idx + 1}")
            predicted = {"Complaint": 1, "Non-Complaint": 0}[result["cdo"]]
            validation_df.loc[idx, "predicted_label"] = predicted
            if os.path.exists("complaints_with_multi_agentic_framework_cesamard42.csv"):
                # Append without header if file exists
                validation_df.to_csv("complaints_with_multi_agentic_framework_cesamard42.csv", 
                                mode='a', header=False, index=False)
            else:
                # Write with header if file doesn't exist
                validation_df.to_csv("complaints_with_multi_agentic_framework_cesamard42.csv", 
                                index=False)
        else:
            print(f"No result generated for review {idx + 1}")
    except Exception as e:
        print(f"Error processing review {idx + 1}: {e}")
        continue

    
    # Get true labels for the processed reviews using the original indices
true_labels = validation_df['label'].tolist()
predicted_labels = validation_df['predicted_label'].tolist()

print("\nMulti agent Zero-Shot Results:")
print(classification_report(true_labels, predicted_labels))
