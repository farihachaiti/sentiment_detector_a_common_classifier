
import sys
from pathlib import Path



project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import AutoTokenizer
import pandas as pd
import os
import numpy as np
from schemas.prompts import VER_GENERATOR_PROMPT3



class LLaVAComplaintDataset(Dataset):
    def __init__(self, df, image_root, processor, size):
        self.data = df.reset_index(drop=True)
        self.image_root = image_root
        #self.tokenizer = tokenizer
        self.processor = processor
        self.size = 224

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        '''image_path = os.path.join(self.image_root, row["image_path"])
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")'''
    
        # Process image
        try:
            image = Image.open(row["image_paths"]).convert("RGB")
            image = image.resize((224, 224))
        except Exception:
            print(f"[Skipping] Bad image at index {idx}: {row['image_paths']}")
            return self.__getitem__((idx + 1) % len(self))  # Retry with next index

        
        # Multimodal prompt (or plain)
        #prompt = f"<image> {row['text']}"
        
        target = row["regenerated_review"]
        
        prompt = VER_GENERATOR_PROMPT3.format(text=row['text'], image=row['image_paths'])
        max_allowed_tokens = 1024  # or whatever max_length your model supports
        prompt = prompt[:max_allowed_tokens] 
        target = target[:max_allowed_tokens]
    
        messages = [
            {"role": "system", 
            "content": [
                {"type": "text", "text": prompt}
            ]},
            {"role": "user", 
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": f"Original review: {row['review_id']}.  " + f"{row['text']}"},
            ]},
            {"role": "assistant", 
            "content": [
                {"type": "text", "text": target}
            ]}
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=False)
        # skip this sample


        # Tokenize prompt separately to get its length
        prompt_encoding = self.processor.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=128,
            truncation=True
        )
        prompt_length = prompt_encoding["input_ids"].shape[1]

        max_length = min(2054, self.processor.tokenizer.model_max_length)

        # --- NEW: manual length check ---
        tokens = self.processor.tokenizer(prompt)["input_ids"]
        if len(tokens) > max_length:
            print(f"[Truncating] Sample {idx} too long: {len(tokens)} tokens -> {max_length}")
            tokens = tokens[:max_length]
            # Decode back into truncated prompt
            prompt = self.processor.tokenizer.decode(tokens, skip_special_tokens=False)

        
        # Tokenize full input (prompt + target)
        encoding = self.processor(
            images=image,
            text=prompt,
            text_target=target,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )


        input_ids = encoding["input_ids"].squeeze(0)
        labels = encoding["labels"].squeeze(0)
        # Ensure labels length matches input_ids length
        if labels.shape[0] < input_ids.shape[0]:
            pad_len = input_ids.shape[0] - labels.shape[0]
            pad = torch.full((pad_len,), -100, dtype=labels.dtype, device=labels.device)
            labels = torch.cat([labels, pad], dim=0)
        elif labels.shape[0] > input_ids.shape[0]:
            labels = labels[:input_ids.shape[0]]
        pixel_values = encoding["pixel_values"].squeeze(0)
        image_sizes = encoding["image_sizes"].squeeze(0)

        assert pixel_values is not None, f"pixel_values is None for index {idx}"
        assert isinstance(pixel_values, torch.Tensor), f"pixel_values is not a tensor: {type(pixel_values)}"
        if pixel_values is None:
            print(f"[Warning] Failed image at index {idx}: {image_path}")
            print(f"[Skipping] pixel_values is None at index {idx}")
            return self.__getitem__((idx + 1) % len(self)) 

        return {
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_sizes": image_sizes,
        }