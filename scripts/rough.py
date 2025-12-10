import pandas as pd    
import os

    

    # The response is a dictionary, extract the content


def process_review(review, idx):
    try:

        if 'type' and 'text' in review['ver']:
            content = review['ver'].split(':')[-1].strip('} ')
            print(content)
            if isinstance(content, str):
                # If content is a string, look for 'Rewritten review:'
                start_marker = "Rewritten review:"
                start_idx = content.find(start_marker)
                if start_idx != -1:
                    content = content[start_idx + len(start_marker):].strip().strip('"\'')
                return content.strip('"\'')
            return str(content)  # Return string representation if not in expected format
        return str(review['ver'])  # Return string representation if not a dict or missing content
    except Exception as e:
        print(f"Error extracting rewritten review: {e}")
        return str(review['ver'])

encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
df = None

for encoding in encodings:
    try:
        df = pd.read_csv("llm_ver_generator.csv", encoding=encoding)
        print(f"Successfully read file with {encoding} encoding")
        break
    except UnicodeDecodeError:
        print(f"Failed to read with {encoding} encoding, trying next...")
    continue
if df is None:
    raise ValueError("Failed to read the CSV file with any of the attempted encodings")
results = []
for idx, review in df.iterrows():
    result = process_review(review, idx)
    if result:
        results.append(result)
        
        # Save results after each review
        result_df = pd.DataFrame([result])
        
        if os.path.exists("rough.csv"):
            # Append without header if file exists
            result_df.to_csv("rough.csv", 
                            mode='a', header=False, index=False)
        else:
            # Write with header if file doesn't exist
            result_df.to_csv("rough.csv", 
                            index=False)