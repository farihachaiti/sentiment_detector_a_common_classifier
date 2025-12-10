from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
import pandas as pd
#device = "cuda:0" if torch.cuda.is_available() else "cpu"
from tqdm import tqdm
import requests
from io import BytesIO
import os
# Load your model and processor
model_name_or_path = "result2/"  # or your HF model name
processor = AutoProcessor.from_pretrained(model_name_or_path)
model = LlavaOnevisionForConditionalGeneration.from_pretrained(model_name_or_path)
#pipe = pipeline("text-generation", model=model, tokenizer=processor.tokenizer, device_map="auto", token=hf_token)
model.to("cpu")
model.eval()



text = "The purple one bled even after I put it in oxy for several hours. What you see here is the laundry bag I had it in. I spilt water in the laundry bin and this is the result. I’m just glad the only things it bled onto were those sleeves.<br />Also, these are made for someone with a big head."
#text = prompt.format(review=text)

text2 = "5 different bottles had loose lids which caused the polish to pour out all throughout the box. I was so excited to get these colors and now that's just ruined with a sticky mess I honestly just don't even want to deal with having to clean up. I'd honestly like a replacement but it's not even worth the hassle of having to go out to do a return and ship it back 😔."
#text2 = prompt.format(review=text2)


#messages = [
#    {
#        "role": "system",
#        "content":  [
#            {"type": "text", "text": prompt},
#        ],
#    },
#    {
#        "role": "user",
#        "content": [
#            {"type": "image", "url": "/home/fariha/custom/images/Theybleed.jpg"},
#            {"type": "text", "text": f"Original review: {text}"},
#        ],
#    },
#]

# Prepare multimodal prompt (example)
def generate_ver(text, image_path):
    prompt = (
    "You are an expert review rewriter. "
    "First, determine whether the review is positive or negative. "
    "Then, rewrite the review to be much longer, more detailed, clearer, and more informative, elaborating on the detected sentiment. "
    "If the review is positive, expand on the positive aspects and provide more helpful context. "
    "If the review is negative, elaborate on the complaints and issues. "
    "Make the rewritten review as comprehensive as possible. Answer in plain text. Just the review and do not add any heading."
    )

    # Load the image as a PIL object
    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "system",
            "content":  [
                {"type": "text", "text": prompt},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "url": image_path},
                {"type": "text", "text": f"Original review: {text}"},
            ],
        },
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        max_length=2054,         # or whatever you need
        truncation=False         # <--- add this!
    )
    output = model.generate(**inputs, max_new_tokens=2054)

    decoded = processor.decode(output[0][2:], skip_special_tokens=True)
    rewritten = decoded.split("Rewritten review:")[-1].strip()
    return rewritten

def download_image(url, review_id):
    try:
        response = requests.get(url, timeout=5)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        filename = f"{review_id.replace(' ', '')[:20]}.jpg"
        path = os.path.join("images", filename)
        img.save(path)
        return path  # Return the full local path
    except Exception as e:
        print(f"Failed for {url}: {e}")
        return None



df = pd.read_csv("complaints_with_images.csv")[1501:3000]  # Reduce to 5 samples for testing
#df = df.dropna(subset=['image_url', 'review_body', 'annotation'])
#label_map = {"Complaint": 1, "Non-Complaint": 0}
#df["label"] = df["annotation"].map(label_map)
def clean_text(text):
    return str(text).strip().lower()

#df["text"] = df["review_body"] + df["review_body"].apply(lambda x: f"Original review: {x}\n\n"
#        "First, determine whether the review is positive or negative. "
#        "Then, rewrite the review to be much longer, more entailed, clearer, and more informative, elaborating on the detected sentiment. "
#        "If the review is positive, expand on the positive aspects and provide more helpful context. "
#        "If the review is negative, elaborate on the complaints and issues. "
#        "Make the rewritten review as comprehensive as possible.")

tqdm.pandas()
df["image_path"] = df.apply(lambda row: download_image(row["image_url"], row["review_id"]), axis=1)
df = df[df["image_path"].notna()]
df["regenerated_ver"] = df.progress_apply(
    lambda row: generate_ver(row["review_body"], row["image_path"]), axis=1
)

print("Saving to CSV...")
# Create a fresh DataFrame with all original columns plus regenerated review
clean_df = df[['review_id', 'image_url', 'annotation', 'review_body', 'regenerated_ver']].copy()

# Ensure all columns are properly formatted
clean_df['review_id'] = clean_df['review_id'].astype(str)
clean_df['image_url'] = clean_df['image_url'].astype(str)
clean_df['annotation'] = clean_df['annotation'].astype(str)
clean_df['review_body'] = clean_df['review_body'].astype(str)
clean_df['regenerated_ver'] = clean_df['regenerated_ver'].astype(str)

# Save to a fresh CSV file
clean_df.to_csv("complaints_with_regenerated_ver3.csv", index=False, encoding="utf-8")
print("Fresh CSV saved successfully as 'complaints_with_regenerated_ver.csv'!")