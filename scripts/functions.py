import requests
from PIL import Image
from io import BytesIO
import os
import re
import string
import emoji
import re
import string
import unicodedata


def download_image(url, review_id):
    try:
        os.makedirs("images", exist_ok=True)
        response = requests.get(url, timeout=5)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        filename = f"{review_id.replace(' ', '')[:20]}.jpg"
        path = os.path.join("images", filename)
        img.save(path)
        return filename
    except Exception as e:
        print(f"Failed for {url}: {e}")
        return None




def clean_text(text):
    """
    Clean and process text to get only valid strings.
    - Removes HTML entities
    - Normalizes Unicode (e.g., ０.８ → 0.8, smart quotes → ")
    - Removes non-printable and non-ASCII characters
    - Collapses multiple spaces/newlines/tabs
    """
    if not isinstance(text, str):
        return ""
    text = emoji.demojize(text)
    
    # Normalize Unicode (fix weird chars like ◦, full-width digits, etc.)
    text = unicodedata.normalize("NFKC", text)

    # Basic cleanup
    text = str(text).strip().replace('\n', ' ').replace('\\n', ' ') 

    # Remove HTML entities
    text = re.sub(r'&[a-z0-9]+;', ' ', text)
    
    # Remove non-printable characters
    text = ''.join(char for char in text if char in string.printable)
    
    # Replace multiple spaces, newlines, tabs with a single space
    text = ' '.join(text.split())
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    return text

def is_valid_image(path):
    try:
        img = Image.open(path)
        img.verify()
        return True
    except Exception:
        return False

def safe_is_valid_image(p):
    if p is None:
        return False
    full_path = os.path.join("images", p)
    return is_valid_image(full_path)


def extract_classification(response):
    # Try multiple patterns to extract the classification
    patterns = [
        r"classification would be '([^']+)'",  # Matches: "classification would be 'Non-Complaint'"
        r"classified as '([^']+)'",           # Matches: "classified as 'Non-Complaint'"
        r"classification is '([^']+)'",       # Matches: "classification is 'Non-Complaint'"
        r"'([^']+)'$"                         # Matches the last quoted word
    ]
    
    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            classification = match.group(1).strip()
            # Validate it's either 'Complaint' or 'Non-Complaint'
            if classification.lower() in ['positive', 'negative', 'neutral']:
                return classification
    
    # If no pattern matched, try to find 'Non-Complaint' or 'Complaint' in the text
    if 'positive' in response.lower():
        return 'positive'
    elif 'negative' in response.lower() and 'positive' not in response.lower():
        return 'negative'
    elif 'neutral' in response.lower() and 'positive' not in response.lower() and 'negative' not in response.lower():
        return 'neutral'
    
    # Default to 'neutral' if nothing else matches
    return 'neutral'

