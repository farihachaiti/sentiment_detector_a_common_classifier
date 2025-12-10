# Add the project root to the Python path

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
from schemas.prompts import VER_GENERATOR_PROMPT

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
        image_paths = []

        if isinstance(row.get("image_paths"), list):
            image_paths = row["image_paths"]
            
        elif row.get("image_path"):
            image_paths = [os.path.join('Images', row["image_path"])]

    

        
        # Multimodal prompt (or plain)
        #prompt = f"<image> {row['text']}"
        
        target = row["regenerated_review"]
        system_prompt = VER_GENERATOR_PROMPT
        max_allowed_tokens = 2048  # or whatever max_length your model supports
        system_prompt = system_prompt[:max_allowed_tokens]  # cut text to safe length
        individual_sizes = None
        grid_image = None
        images = []
        if image_paths:
           
            for img_path in image_paths:
                try:
                    with Image.open(img_path) as img:
                        # Convert image to RGB and resize
                        image = img.convert("RGB").resize((56, 56))
                        print(img_path)
                        images.append(image)
                        # Add image to conversatio            
                except Exception as e:
                    print(f"Warning: Could not process image {img_path}: {str(e)}")
            if len(images) == 1:
                grid_image = images[0]
                individual_sizes = torch.tensor([[images[0].height, images[0].width]])
            else:
                grid_image, individual_sizes = create_image_grid(images, grid_size=(2, 2)) 
            print(images)
        messages = [
            {"role": "system", 
            "content": [
                {"type": "text", "text": system_prompt}
            ]},
            {"role": "user", 
            "content": [
                {"type": "image", "image": grid_image},
                {"type": "text", "text": f"Original review: {row['review_id']}.  " + f"{row['text']}"},
            ]},
            {"role": "assistant", 
            "content": [
                {"type": "text", "text": target}
            ]}
        ]

        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=False)
     

        # Tokenize prompt separately to get its length
        prompt_encoding = self.processor.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=128,      # or any smaller value you want
            truncation=False
        )
        prompt_length = prompt_encoding["input_ids"].shape[1]

        # Tokenize full input (prompt + target)
        pixel_values = None
        image_sizes = None
        if image_paths:
            encoding = self.processor(
                images=grid_image,
                text=prompt,
                text_target=target,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=2054,
            )
            '''if len(image_paths) > 1:
                pixel_values = encoding["pixel_values"].squeeze(0)
                print('hiiiiiiiiiiiiiiii')
                print(encoding["image_sizes"].shape)
                # Use the individual image sizes, not the grid size
                image_sizes = encoding["image_sizes"].squeeze(0)
                print(image_sizes.shape)
                print("HUMAAAAAAN")
                print('hiiiiiiiiiiiiiiii')
                print(image_sizes.dim())
            else:'''
            pixel_values = encoding["pixel_values"].squeeze(0)
            # Get the image sizes from the processor output
            
            print(encoding["image_sizes"].shape)
            image_sizes = encoding["image_sizes"].squeeze(0)  # Shape: [num_images, 2] or [2]
            print("HUMAAAAAAN")
            print('byeeeeeeeeeeeee')
            print(image_sizes.dim())
            print(image_sizes.shape)
    
 
        



        else:
            encoding = self.processor(
                text=prompt,
                text_target=target,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=2054,
            )
            # Create a dummy image tensor with the expected shape
            height = self.processor.image_processor.size["height"]
            width = self.processor.image_processor.size["width"]
            pixel_values = torch.zeros((3, height, width))
            # Create image_sizes tensor with shape [1, 2] containing [height, width]
            image_sizes = torch.tensor([pixel_values.shape[1:]])
            print("ANIMAAAAAAAL")
            print(image_sizes.shape)
        input_ids = encoding["input_ids"].squeeze(0)
        labels = input_ids.clone()
        labels[:prompt_length] = -100  # mask out the prompt
        

        label = int(row["label"])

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


def create_image_grid(images, grid_size=(2, 2)):
    """Combine multiple images (up to 3) into a single grid image"""
    from PIL import Image
    
    # Store individual sizes first
    individual_sizes = torch.tensor([[img.height, img.width] for img in images])
    
    if len(images) == 1:
        return images[0], individual_sizes  # Return image and sizes

    # Limit to maximum 3 images
    if len(images) > 3:
        images = images[:3]
        individual_sizes = individual_sizes[:3]  # Also truncate sizes
        print(f"Limited to 3 images, ignoring the rest")
    
    # Adjust grid size to fit the images
    if len(images) <= 2:
        # Use 1x2 or 2x1 grid for 2 images
        grid_width = len(images)
        grid_height = 1
    else:
        # Use 2x2 grid but only fill 3 positions for 3 images
        grid_width = 2
        grid_height = 2
    
    # Resize all images to the same size (use the first image's size)

    base_size = images[0].size
    resized_images = [img.resize(base_size) for img in images]
    
    # Create single grid image
    grid_img = Image.new('RGB', (base_size[0] * grid_width, base_size[1] * grid_height))
    
    # Place images in the grid
    for idx, img in enumerate(resized_images):
        if idx >= grid_width * grid_height:  # Safety check
            break
        x = (idx % grid_width) * base_size[0]
        y = (idx // grid_width) * base_size[1]
        grid_img.paste(img, (x, y))
    grid_size_tensor = torch.tensor([[grid_img.height, grid_img.width]])
    # Return the single grid image and individual sizes
    return grid_img, grid_size_tensor

# Usage: Reduce 4 images to 1 grid image
