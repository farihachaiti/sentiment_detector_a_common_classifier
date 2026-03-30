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


def extract_classification(response, classification_type="humor"):
    # Try multiple patterns to extract the classification
    patterns = [
        r"classification would be '([^']+)'",  # Matches: "classification would be 'Non-Complaint'"
        r"classified as '([^']+)'",           # Matches: "classified as 'Non-Complaint'"
        r"classification is '([^']+)'",       # Matches: "classification is 'Non-Complaint'"
        r"'([^']+)'$"                         # Matches the last quoted word
    ]
    classification = None
    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            classification = match.group(1).strip()
            # Validate it's either 'Complaint' or 'Non-Complaint'
            if classification_type == "humor" and classification.lower() in ['humorous', 'not_humorous']:
                return classification
            elif classification_type == "sentiment" and classification.lower() in ['positive', 'negative', 'neutral']:
                return classification
    
    # If no pattern matched, try to find 'Non-Complaint' or 'Complaint' in the text
    if classification_type == "sentiment":
        if 'positive' in response.lower() and 'negative' not in response.lower() and 'neutral' not in response.lower():
            return 'Positive'
        elif 'negative' in response.lower() and 'positive' not in response.lower() and 'neutral' not in response.lower():
            return 'Negative'
        elif 'neutral' in response.lower() and 'positive' not in response.lower() and 'negative' not in response.lower():
            return 'Neutral'
        else:
            return 'Neutral'
    if classification_type == "complaint":
        if 'complaint' in response.lower() and 'non-complaint' not in response.lower():
            return 'Complaint'
        elif 'non-complaint' in response.lower():
            return 'Non-Complaint'
        else:
            return 'Non-Complaint'
    elif classification_type == "humor":
        if 'humorous' in response.lower() and 'not_humorous' not in response.lower():
            return 'Humorous'
        elif 'not_humorous' in response.lower():
            return 'Not_Humorous'
        else:
            return 'Not_Humorous'
    elif classification_type == "sarcasm":
        if 'sarcastic' in response.lower() and 'not_sarcastic' not in response.lower():
            return 'Sarcastic'
        elif 'not_sarcastic' in response.lower():
            return 'Not_Sarcastic'
        else:
            return 'Not_Sarcastic'
    elif classification_type == "offense":
        if 'offensive' in response.lower() and 'not_offensive' not in response.lower():
            return 'Offensive'
        elif 'not_offensive' in response.lower():
            return 'Not_Offensive'
        else:
            return 'Offensive'
    elif classification_type == "motivation":
        if 'motivational' in response.lower() and 'not_motivational' not in response.lower():
            return 'Motivational'
        elif 'not_motivational' in response.lower():
            return 'Not_Motivational'
        else:
            return 'Motivational'
    elif classification_type == "overall_humor":
        final_response = ""
        digits = re.findall(r'\d', classification)
        if len(digits) >= 4:
            humor = "Humorous" if digits[0] == '1' else "Not_Humorous"
            sarcasm = "Sarcastic" if digits[1] == '1' else "Not_Sarcastic"
            offense = "Offensive" if digits[2] == '1' else "Not_Offensive"
            motivation = "Motivational" if digits[3] == '1' else "Not_Motivational"
            final_response = f"{humor}, {sarcasm}, {offense}, {motivation}"
        elif not digits:
            if 'humorous' in response.lower() and 'not_humorous' not in response.lower():
                final_response += 'Humorous'
            elif 'not_humorous' in response.lower():
                final_response += 'Not_Humorous'
            else:
                final_response += 'Not_Humorous'
            if 'sarcastic' in response.lower() and 'not_sarcastic' not in response.lower():
                final_response += ', Sarcastic'
            elif 'not_sarcastic' in response.lower():
                final_response += ', Not_Sarcastic'
            else:
                final_response += ', Not_Sarcastic'
            if 'offensive' in response.lower() and 'not_offensive' not in response.lower():
                final_response += ', Offensive'
            elif 'not_offensive' in response.lower():
                final_response += ', Not_Offensive'
            else:
                final_response += ', Offensive'
            if 'motivational' in response.lower() and 'not_motivational' not in response.lower():
                final_response += ', Motivational'
            elif 'not_motivational' in response.lower():
                final_response += ', Not_Motivational'
            else:
                final_response += ', Motivational'
        else:
            final_response = 'Not_Humorous, Not_Sarcastic, Offensive, Motivational'
        return final_response
    # Default to 'neutral' if nothing else matches
    
