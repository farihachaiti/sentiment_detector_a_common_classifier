import numpy as np
import pandas as pd
from PIL import Image
import torch
from sentence_transformers import SentenceTransformer
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os
import requests
from io import BytesIO
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
import clip

# --- 1. Load Models ---
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# Text model (LLM embedding) - Use a compatible sentence-transformers model
text_model = SentenceTransformer('all-MiniLM-L6-v2')  # Free, fast, good quality

# Image model (Vision embedding)
vision_model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
#model, preprocess = clip.load('ViT-B/32', device)
#vision_model.eval()
feature_extractor = torch.nn.Sequential(*list(vision_model.children())[:-1])  # Remove final classification layer
model, preprocess = clip.load('ViT-B/32', device=device)
model = model.to(device)
## Image preprocessing
#preprocess = transforms.Compose([
#    transforms.Resize(256),
#    transforms.CenterCrop(224),
#    transforms.ToTensor(),
#    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#])

# --- 2. Feature Extraction Functions ---

def get_text_embedding(text):
    return text_model.encode(text)

def get_image_embedding(image_path):
    # Construct the full path to the image
    full_image_path = os.path.join("images", image_path)
    img = Image.open(full_image_path).convert("RGB")
    img_tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        features = feature_extractor(img_tensor).squeeze().numpy()  # shape: (2048,)
    return features

# --- 3. Prepare Dataset ---

# Example: Load your data
df = pd.read_csv("dataset/CESAMARD_dataset.csv")
label_map = {"Complaint": 1, "Non-Complaint": 0}
df["label"] = df["Complaint"]
df["gen_label"] = df["cdo"].map(label_map)

# Check for NaN values after label mapping
#print(f"NaN values in annotation: {df['annotation'].isna().sum()}")
#print(f"NaN values in label: {df['label'].isna().sum()}")
#print(f"Unique annotation values: {df['annotation'].unique()}")

#df = df.dropna(subset=['label', 'regenerated_ver'])
def clean_text(text):
    return str(text).strip().lower()


df["ver"] = df["regenerated_ver"].apply(clean_text)
df["review"] = df["review_body"].apply(clean_text)
df["review"] = df["review"].str.slice(0, 512)
df["title"] = df["review_id"].apply(clean_text)
df["image_description"] = df["image_description"].apply(clean_text)

os.makedirs("result_complaint_detector", exist_ok=True)
def download_image(url, review_id):
    try:
        response = requests.get(url, timeout=5)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        filename = f"{review_id.replace(' ', '')[:20]}.jpg"
        path = os.path.join("images", filename)
        img.save(path)
        return filename
    except Exception as e:
        print(f"Failed for {url}: {e}")
        return None
def is_valid_image(path):
    try:
        img = Image.open(path)
        img.verify()
        return True
    except Exception:
        return False


# Step 1: Download images
#df["image_path"] = df.apply(lambda row: download_image(row["image_url"], row["review_id"]), axis=1)

# Step 2: Drop rows where download failed
#df = df[df["image_path"].notna()]

# Step 3: Keep only rows with valid image files
def safe_is_valid_image(p):
    if p is None:
        return False
    full_path = os.path.join("images", p)
    return is_valid_image(full_path)

#df = df[df["image_path"].apply(safe_is_valid_image)].reset_index(drop=True)

def get_image_size(image_path):
    try:
        with Image.open(os.path.join("images", image_path)) as img:
            return img.size[::-1]  # (height, width)
    except Exception:
        return None


#df["image_sizes"] = df["image_path"].apply(get_image_size)
#df = df[df["image_sizes"].notna()].reset_index(drop=True)
# For demonstration, let's assume df has columns: 'review_body', 'image_path', 'label'
# label: 1 for complaint, 0 for non-complaint

X = []
y = []
#for idx, row in df.iterrows():
#    text_feat = get_text_embedding(row['text'])  # shape: (384,)
#    img_feat = get_image_embedding(row['image_path'])   # shape: (2048,)
#    combined = np.concatenate([text_feat, img_feat])    # shape: (2432,)
#    X.append(combined)
#    y.append(row['label'])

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
            
    return valid_paths if valid_paths else None

# Step 1: Download images
df["Image_urls"] = df["Image_urls"][:3]
df["image_paths"] = df["Image_urls"].apply(get_valid_image_paths)

# Filter out rows with no valid images
#df = df[df["image_paths"].notna()].reset_index(drop=True)

if len(df) == 0:
    raise ValueError("No valid reviews found in the dataset")


#for idx, row in df.iterrows():
#    text_feat = get_text_embedding(row['text'])  # shape: (384,)
#    img_feat = get_image_embedding(row['image_path'])   # shape: (2048,)
#    combined = np.concatenate([text_feat, img_feat])    # shape: (2432,)
#    X.append(combined)
#    y.append(row['label'])
def process_images(image_paths):
    """Process multiple images and return their average features."""
    if not image_paths:  # If no images, return zeros
        return np.zeros(2048)  # Assuming 2048 is the feature dimension
    
    all_features = []
    for img_path in image_paths:
        try:
            # Skip if path is invalid or file doesn't exist
            if not img_path or not os.path.exists(img_path):
                continue
                
            # Process image
            image = Image.open(img_path).convert("RGB")
            image_tensor = preprocess(image).unsqueeze(0).to('cpu')  # Ensure on CPU
            
            # Extract features
            with torch.no_grad():
                features = feature_extractor(image_tensor).squeeze().cpu().numpy()
                if features.size > 0:  # Only add if we got valid features
                    all_features.append(features)
                
        except Exception as e:
            print(f"Error processing image {img_path}: {e}")
    
    # Return average of all features, or zeros if no valid images
    return np.mean(all_features, axis=0) if all_features else np.zeros(2048)
with torch.no_grad():
    for idx, row in df.iterrows():
        # Load image from file path
        f'''ull_image_path = os.path.join("images", row['image_path'])
        image = Image.open(full_image_path).convert("RGB")
        image_input = preprocess(image).unsqueeze(0).to(device)'''
        
        # Tokenize text properly
        #text_inputs = clip.tokenize(row['text']).to(device)
        
        # Get CLIP features

        text_features = get_text_embedding(row['ver'])
        text_features_2 = get_text_embedding(row['review'])
        text_features_3 = get_text_embedding(row['title'])
        text_features_4 = get_text_embedding(row['image_description'])
        image_features = process_images(row['image_paths'])
        # Convert to numpy and concatenate
        #image_features_np = image_features.flatten()
        text_features_np = text_features.flatten()
        text_features_2_np = text_features_2.flatten()
        text_features_3_np = text_features_3.flatten()
        text_features_4_np = text_features_4.flatten()
        # Add gen_label as an additional feature
        gen_label = np.array([row['gen_label']])
        combined_features = np.concatenate([text_features_np, text_features_2_np, text_features_3_np, text_features_4_np, image_features])
        X.append(combined_features)
        y.append(row['label'])

X = np.stack(X)
y = np.array(y)

print(f"Processed {len(X)} samples with {len(X[0])} features each")
# --- 4. Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- 5. Train Classifier ---
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
y_true = df['label'].values
y_gen = df['gen_label'].values 
# --- 6. Evaluate ---
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))



p, r, f1, _ = precision_recall_fscore_support(y_true, y_gen, average='binary')
cm = confusion_matrix(y_true, y_gen)
acc = accuracy_score(y_true, y_gen)
print("Generator vs gold — Acc:", acc, "P:", p, "R:", r, "F1:", f1)
print("Confusion matrix:\n", cm)


import csv

def find_longest_text_csv(csv_file, column_name):
    longest_text = ""
    longest_length = 0
    longest_row = 0
    
    with open(csv_file, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        
        for i, row in enumerate(reader):
            text = str(row[column_name])
            if len(text) > longest_length:
                longest_text = text
                longest_length = len(text)
                longest_row = i + 1  # +1 for header row
    
    #print(f"Longest text: '{longest_text}'")
    print(f"Length: {longest_length} characters")
    print(f"Row number: {longest_row}")
    
    return longest_text, longest_length, longest_row

# Usage
longest, length, row = find_longest_text_csv('dataset/CESAMARD_dataset.csv', 'Review')
longest_text = df["Review"].str.len().max()

#row_num = df["Review"].str.len().idxmax()
#print("Row number (index):", row_num)
print("Longest text:", length)
print("Row number (index):", row)

predicted_labels = []
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
predicted_labels = []
for idx, review in test_df.iterrows():
        try:
            result = process_review(review, idx, llm)
            if result:
                predicted_labels.append(result)
