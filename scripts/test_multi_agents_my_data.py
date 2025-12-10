import os
import sys

# Add the project root directory to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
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

def invoke_with_handoff(graph, state, config):
    # --- Ensure last message is a HumanMessage before invoke ---
    if state["messages"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage):
            state["messages"].append(
                HumanMessage(content=last.content, name="handoff_in")
            )

    # --- Call the graph ---
    result = graph.invoke(state, config=config)

    # --- Ensure result ends with HumanMessage ---
    if result.get("messages"):
        last = result["messages"][-1]
        if isinstance(last, AIMessage):
            result["messages"].append(
                HumanMessage(content=last.content, name="handoff_out")
            )

    return result

def resume_with_handoff(graph, state, config):
    # --- Ensure last message is HumanMessage before resuming ---
    if state.get("messages"):
        last = state["messages"][-1]
        if isinstance(last, AIMessage):
            state["messages"].append(
                HumanMessage(content=last.content, name="handoff_in")
            )
    # --- Resume graph ---
    result = graph.invoke(Command(resume=HumanMessage(content=f"Give me Judge Agent's response")), 
                config=config)
    # --- Ensure resumed result ends with HumanMessage ---
    if result.get("messages"):
        last = result["messages"][-1]
        if isinstance(last, AIMessage):
            result["messages"].append(
                HumanMessage(content=last.content, name="handoff_out")
            )
    print(result)
    return result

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

def main():
    # Load and prepare data
    torch.cuda.empty_cache()
    '''df = pd.read_csv("dataset/complaints_with_images.csv")[:100]
    
    df["text"] = df["review_body"].apply(clean_text)
    
    # Truncate reviews longer than 1024 characters to prevent memory issues
    df["text"] = df["text"].str.slice(0, 512)
    
    df["image_path"] = df.apply(lambda row: download_image(row["image_url"], row["review_id"]), axis=1)
    df = df[df["image_path"].notna()].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No valid reviews found in the dataset")'''
    df = pd.read_csv("dataset/complaints_with_images.csv")[:3000]


    
    df["text"] = df["Review"].apply(clean_text)

    df["review_id"] = df["Title"].apply(clean_text)
    
    # Truncate reviews longer than 1024 characters to prevent memory issues
    df["text"] = df["text"].str.slice(0, 512)
    # Set label based on rating: >= 3 is non-complaint (0), < 3 is complaint (1)

    # Map the predicted labels if they exist

    label_map = {"Complaint": 1, "Non-Complaint": 0}
    df["predicted_label"] = df["cdo"].map(label_map)
    df["label"] = df["Complaint"].map(label_map)
    nan_rows = df[df['cdo'].isna()].index.tolist()
    print(f"Rows with NaN in 'label' column: {nan_rows}")
    # Function to get all valid local image paths from a list of URLsC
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
    
    # Filter out rows with no valid images (empty lists)
    #df = df[df["image_paths"].apply(len) > 0].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No valid reviews found in the dataset")
    

    # Initialize API keys
    os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")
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
    results = []
    #train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    # Process each review
    '''for idx, review in test_df.iterrows():
        try:
            result = process_review(review, idx, llm)
            if result:
                if result["cdo"] == "Complaint":
                    results.append(1)
                else:
                    results.append(0)
                
                # Save results after each review
                result_df = pd.DataFrame([result])
     
                if os.path.exists("complaints_with_multi_agentic_framework_cesamard6.csv"):
                    # Append without header if file exists
                    result_df.to_csv("complaints_with_multi_agentic_framework_cesamard6.csv", 
                                    mode='a', header=False, index=False)
                else:
                    # Write with header if file doesn't exist
                    result_df.to_csv("complaints_with_multi_agentic_framework_cesamard6.csv", 
                                    index=False)
                
                
                print(f"Saved results for review {idx + 1}")
            else:
                print(f"No result generated for review {idx + 1}")
        except Exception as e:
            print(f"Error processing review {idx + 1}: {e}")
            continue'''
    true_labels = df['label'].tolist()
    predicted_labels = df['predicted_label'].tolist()
    print("\Multi agent Zero-Shot Results:")
    print(classification_report(true_labels, predicted_labels))
    print("\nAll reviews processed successfully!")

    generated_labels = []
    '''for idx, review in test_df.iterrows():
        try:
            image_paths = []
            if isinstance(review.get("image_paths"), list):
                image_paths = review["image_paths"]
            elif review.get("image_path"):
                image_paths = [os.path.join('images', review["image_path"])]
            prompt = """
            You are an expert review detector. 
            Here are a product’s images, accompanied by the user’s review and the review title. The task is to classify the review as either ‘0’
            or ‘1’. Focus on the sentiment of the review. If the 
            review is positive, classify it as "Non-Complaint" meaning the user does not express any dissatisfaction with
            the product. If the review is negative, classify it as "Complaint" where the user is expressing a grievance or issue with
            the product.
            Important!:
            1. Do NOT give description, explanation or your opinion.
            2. Do NOT give any other information other than the classification.
            3. Only respond with a single word: 'Complaint' or 'Non-Complaint'.
            """
            messages = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": prompt},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                            {"type": "text", "text": f"Review: {review['title']}.  " + f"{review['text']}"},
                        ],
                }
            ]
            results = []
            images = []
            if image_paths and isinstance(image_paths, list) and len(image_paths) > 0:
                
                for img_path in image_paths:
                    try:
                        with Image.open(img_path) as img:
                            # Convert image to RGB and resize
                            image = img.convert("RGB").resize((224, 224))
                            images.append(image)
                            # Add image to user's content
                            messages[1]["content"].append({"type": "image", "image": image})
                            
                    except Exception as e:
                        print(f"Warning: Could not process image {img_path}: {str(e)}")
                print(messages)
            
            # Process all images in a single conversation
            with torch.no_grad():
                prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    
                # Process all images at once
                if images:
                    inputs = processor(
                        images=images,
                        text=prompt,
                        truncation=True,
                        max_length=10000,
                        return_tensors='pt',
                        padding=True
                    ).to(device, torch.float16)
                else:
                    inputs = processor(
                        text=prompt,
                        truncation=True,
                        max_length=10000,
                        return_tensors='pt',
                        padding=True
                    ).to(device, torch.float16)
        
                torch.cuda.empty_cache()
                with torch.cuda.amp.autocast():
                    output = model.generate(**inputs, max_new_tokens=128, length_penalty=0.5, top_p=1.0, temperature=1.0, top_k=0, repetition_penalty=1.2, no_repeat_ngram_size=3)
                
                text_output = processor.decode(output[0], skip_special_tokens=True)
                print(text_output.split("assistant")[-1].strip())
                #match = re.search(r":\s*([01])\b", text_output)
                if "complaint" in text_output.split("assistant")[-1].strip().lower() and ("non-complaint" or "non-complain" or "non" or "positive" not in text_output.split("assistant")[-1].strip().lower()):
                    classification = 1
                else:
                    classification = 0
            print("hiiiiiiiiiiiiiiiiii", classification)
            # Ensure classification is an integer
            classification = int(classification)
            predicted_labels.append(classification)
            
            result = {
                "review_id": review["review_id"],
                "complaint": classification,
            }
            if result:
                results.append(result)
                
                # Save results after each review
                result_df = pd.DataFrame([result])
                
                if os.path.exists("complaints_with_multi_agentic_framework_cesamard5.csv"):
                    # Append without header if file exists
                    result_df.to_csv("complaints_with_multi_agentic_framework_cesamard5.csv", 
                                    mode='a', header=False, index=False)
                else:
                    # Write with header if file doesn't exist
                    result_df.to_csv("complaints_with_multi_agentic_framework_cesamard5.csv", 
                                    index=False)
        except Exception as e:
            print(f"Error processing review {review['review_id']}: {e}")
            continue'''
    true_labels = df['label'].tolist()
    df["generated_label"] = df["output"]
    generated_labels = df["generated_label"].tolist()
    true_labels = df["label"].tolist()
    print("\nLLaVA Zero-Shot Results:")
    print(classification_report(true_labels, generated_labels))



    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

    # Compute token lengths for each row
    df["token_length"] = df["Review"].apply(lambda x: len(tokenizer.encode(str(x), add_special_tokens=False)))

    # Find max token length
    longest_tokens = df["token_length"].max()

    # Get the actual longest text by tokens
    longest_text = df.loc[df["token_length"].idxmax(), "Review"]
    row_index = df["token_length"].idxmax()   # gives DataFrame index
    row_number = row_index + 2 
    print("Row index (pandas):", row_index)
    print("Longest text by tokens:", longest_text)
    print("Token length:", longest_tokens)
           




if __name__ == "__main__":
    main()