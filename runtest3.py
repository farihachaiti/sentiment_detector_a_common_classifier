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
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import LlavaForConditionalGeneration, LlavaForConditionalGeneration, AutoModelForImageTextToText
from transformers import pipeline, AutoTokenizer
import torch
import tarfile
import tempfile
from pathlib import Path
import numpy as np
import random
import uuid

load_dotenv()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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

def process_review(review, index, llm, vlm_tokenizer, vlm_processor, vlm_model):
    try:

        print(f"\nProcessing utterance {index + 1} (ID: {review['review_id']})")
        
        # Process all images for this review
        video_paths = []
        image_paths = []
        if isinstance(review.get("video_paths"), list) and review["video_paths"]:
            video_paths = [path for path in review["video_paths"] if os.path.exists(path) and os.path.getsize(path) > 0]
        elif review.get("video_paths") and os.path.exists(review["video_paths"]) and os.path.getsize(review["video_paths"]) > 0:
            video_paths = [review["video_paths"]]

        if isinstance(review.get("image_paths"), list) and review["image_paths"]:
            image_paths = [path for path in review["image_paths"] if os.path.exists(path) and os.path.getsize(path) > 0]
        elif review.get("image_paths") and os.path.exists(review["image_paths"]) and os.path.getsize(review["image_paths"]) > 0:
            image_paths = [review["image_paths"]]

        print(review["review_id"])
        initial_state = {
            "messages": [],
            "review_text": review["text"],
            "review_images": image_paths,  # List of all image paths
            "review_videos": video_paths,
            "review_id": str(review["review_id"]),
            "multimedia_description": "",
            "iterator": 0,
            "last_score": 0.0,
            "current_score": 0.0,
            "second_last_score": 0.0,
            "classifierResponse": "",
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
        video_info = "\n".join([f"- {os.path.basename(img)}" for img in video_paths]) if video_paths else "No videos"
        initial_state["messages"].append(
            HumanMessage(content=f"Classify Sentiment for the Given Text:\n\n{review['text']}\n\nVideos:\n{video_info}")
        )
        thread_id = str(uuid.uuid4())
        app = SupervisorAgent(
            config={"configurable": {"thread_id": thread_id}}, 
            state=initial_state
        ) 
        app_result = app("supervisor", initial_state, 
            config={"configurable": {"thread_id": thread_id}}, 
                        is_react_agent=True, model=llm, vlm_tokenizer=vlm_tokenizer, vlm_processor=vlm_processor, vlm_model=vlm_model, classification_type="overall_humor")
        # Generate and save graph for the first review only
        #if index == 0:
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
        CO = state["classifierResponse"].content if hasattr(state["classifierResponse"], 'content') else str(state["classifierResponse"])
        VER = state["agents"]["ver_generator_agent"]['history']['messages'].content if hasattr(state["agents"]["ver_generator_agent"]['history']['messages'], 'content') else str(state["agents"]["ver_generator_agent"]['history']['messages'])
        multimedia_description = state["multimedia_description"] if isinstance(state["multimedia_description"], str) else str(state["multimedia_description"])

        result = {
            "serial_id": review["review_id"],
            "image_paths": image_paths,
            "video_paths": video_paths,
            "multimedia_description": multimedia_description,
            "text_body": review["text"],
            "regenerated_ver": VER,
            "classifierResponse": CO,

        }
   
        return result
        
    except Exception as e:
        print(f"Error processing Utterance {index + 1}: {e}")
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
    # Try different encodings to handle special characters
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    df = None
    
    for encoding in encodings:
        try:
            df = pd.read_csv("dataset/2000_testdata.csv", encoding=encoding)[949:999]
            print(f"Successfully read file with {encoding} encoding")
            break
        except UnicodeDecodeError:
            print(f"Failed to read with {encoding} encoding, trying next...")
            continue
    
    if df is None:
        raise ValueError("Failed to read the CSV file with any of the attempted encodings")
    df["text"] = df["corrected_text"].apply(clean_text)

    #df["Utterance_ID"] = df["Sr No."].apply(clean_text)
    #df["Dialogue_ID"] = df["Sr No."].apply(clean_text)
    df["review_id"] = df["corrected_text"].apply(clean_text)
    # Truncate reviews longer than 1024 characters to prevent memory issues
    df["text"] = df["text"].str.slice(0, 1024)
    df["review_id"] = df["review_id"].str.slice(0, 512)

    def get_video_path(dialogue_id, utterance_id, tar_path='dataset/train.tar.gz'):
        """
        Generate the video file path from dialogue ID and utterance ID.
        
        Args:
            dialogue_id (int): The dialogue ID
            utterance_id (int): The utterance ID
            tar_path (str): The path to the tar file
            target_video (str): The name of the target video file
            
        Returns:
            str: The full path to the video file
        """
        target_video = f"train_splits/dia{dialogue_id}_utt{utterance_id}.mp4"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extract(target_video, path=tmp_path)

            video_path = tmp_path / target_video

        return video_path

    # Function to get all valid local image paths from a list of URLs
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
            local_path = os.path.join('dataset', '2000_data', filename)
            
            # Check if file exists and is not empty
            if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
                try:
                    # Try to open the image to verify it's valid
                    from PIL import Image
                    with Image.open(local_path) as img:
                        img.verify()  # Verify it's a valid image
                    valid_paths.append(local_path)
                except (IOError, OSError, Image.UnidentifiedImageError, SyntaxError):
                    print(f"Warning: Invalid image file: {local_path}")
                    continue
        
        return valid_paths   # Return empty list if no valid paths
    
    # Get valid image paths for each row
    df["image_paths"] = df["Image_name"].apply(get_valid_image_paths)
    #df["image_paths"] = df["Image_urls"].apply(get_valid_image_paths)
    df["video_paths"] = None
    #df.apply(lambda row: get_video_path(df["Dialogue_ID"], df["Utterance_ID"]), axis=1)
    # Filter out rows with no valid images (empty lists)
    #df = df[df["image_paths"].apply(len) > 0].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No valid reviews found in the dataset")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Initialize API keys
    os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="float16",
            bnb_4bit_use_double_quant=True,
        )
    hf_token = os.environ.get('HUGGINGFACEHUB_API_TOKEN')
    # For CUDA (GPU)

    llm = HuggingFacePipeline.from_model_id(
        ##model_id="microsoft/Phi-3-mini-4k-instruct",
        #model_id="mistralai/Mistral-7B-Instruct-v0.2",
        #model_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
        #model_id="meta-llama/Llama-3.1-8B-Instruct",
        model_id="Qwen/Qwen3-8B",
        #model_id="openai/gpt-oss-20b",
        task="text-generation",
        pipeline_kwargs=dict(
            max_new_tokens=2054,
            do_sample=False, 
            num_beams=1,             # Greedy decoding — most deterministic
            temperature=0.0,          # Ignored when do_sample=False, but set to default to avoid warnings
            top_p=1.0,                # Same — neutral default
            top_k=50,                 # Same — neutral default
            repetition_penalty=1.1,   # Prevents repetitive loops
            return_full_text=False,
            token=hf_token,
        ),
        model_kwargs={
            "quantization_config": quantization_config,
            "torch_dtype": torch.float16,
            "low_cpu_mem_usage": True,
            "device_map": "auto",
            "attn_implementation": "eager",
            #"temperature":0.0,          # Ignored when do_sample=False, but set to default to avoid warnings
            #"top_p":1.0,                # Same — neutral default
            #"top_k":50,
            #"repetition_penalty":1.1,   # Prevents repetitive loops
        },
    )
    
    #vlm_id = "llava-hf/llava-1.5-13b-hf"
    vlm_id = "Qwen/Qwen3-VL-8B-Instruct"
    vlm_tokenizer = AutoTokenizer.from_pretrained(vlm_id, token=hf_token)
    vlm_processor = AutoProcessor.from_pretrained(
        vlm_id,
        token=hf_token,
    )
    # Initialize model with explicit device map to ensure all parts are on the same device
    vlm_model = AutoModelForImageTextToText.from_pretrained(
        vlm_id,
        token=hf_token,
        quantization_config=quantization_config,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        #device_map={"": "cuda:0"}  # Force all model parts to cuda:0
        device_map="auto"
    ).eval()
   
    # Prepare conversation with all images

    results = []
    
    # Process each review
    for idx, review in df.iterrows():
        try:
            result = process_review(review, idx, llm, vlm_tokenizer, vlm_processor, vlm_model)
            if result:
                results.append(result)
                
                # Save results after each review
                result_df = pd.DataFrame([result])
                
                if os.path.exists("sentimenttest4.csv"):
                    # Append without header if file exists
                    result_df.to_csv("sentimenttest4.csv", 
                                  mode='a', header=False, index=False)
                else:
                    # Write with header if file doesn't exist
                    result_df.to_csv("sentimenttest4.csv", 
                                  index=False)
                
                print(f"Saved results for utterance {idx + 1}")
            else:
                print(f"No result generated for utterance {idx + 1}")
        except Exception as e:
            print(f"Error processing utterance {idx + 1}: {e}")
            continue
    
    print("\nAll utterances processed successfully!")


if __name__ == "__main__":
    main()