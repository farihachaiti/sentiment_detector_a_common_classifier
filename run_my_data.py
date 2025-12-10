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
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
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
        history = list(app_result.get_state_history(app.config))

        # History is ordered from most recent to oldest
        for i, checkpoint in enumerate(history):
            print(f"Step {i}: {checkpoint.values}")
            print(f"Next: {checkpoint.next}")
            print("---")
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
        if history:
            last_good = history[-1]   # last checkpoint
            print("Resuming from checkpoint:", last_good.checkpoint_id)

            # 8. Resume with a fixed denominator
            resumed = app_result.invoke(
                None,
                {
                    "configurable": {
                        "thread_id": 1,
                        "checkpoint_id": last_good.checkpoint_id,
                    }
                },
            )
    print("Final output after recovery:", resumed.values)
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
    df = pd.read_csv("dataset/complaints_with_images.csv")[38:39]
    df["text"] = df["Review"].apply(clean_text)

    df["review_id"] = df["Title"].apply(clean_text)
    
    # Truncate reviews longer than 1024 characters to prevent memory issues
    df["text"] = df["text"].str.slice(0, 512)

    # Function to get all valid local image paths from a list of URLsC
    def get_valid_image_paths(urls_str, review_id):
        if not urls_str or pd.isna(urls_str):
            return []
        
        # Split multiple URLs and process each one, take max 3 images
        urls = [url.strip() for url in urls_str.split(';') if url.strip()][:3]
        valid_paths = []
        print(urls)
        for url in urls:
            # Extract filename from URL (everything after last '/')
            filename = f"{review_id.replace(' ', '')[:20]}.jpg"
            if not filename:
                continue
            print(filename)  
            # Construct potential local path
            local_path = os.path.join('images', filename)
            if os.path.exists(local_path):
                valid_paths.append(local_path)
            print(local_path)
        return valid_paths  # Return empty list if no valid paths
    
    # Get valid image paths for each row
    df["image_paths"] = df.apply(lambda row: get_valid_image_paths(row["Image_urls"], row["Title"]), axis=1)
    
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
    # Process each review
    for idx, review in df.iterrows():
        try:
            print(review)
            result = process_review(review, idx, llm)
            if result:
                results.append(result)
                
                # Save results after each review
                result_df = pd.DataFrame([result])
                
                if os.path.exists("complaints_with_multi_agentic_framework_my_data2.csv"):
                    # Append without header if file exists
                    result_df.to_csv("complaints_with_multi_agentic_framework_my_data2.csv", 
                                  mode='a', header=False, index=False)
                else:
                    # Write with header if file doesn't exist
                    result_df.to_csv("complaints_with_multi_agentic_framework_my_data2.csv", 
                                  index=False)

                
                
                print(f"Saved results for review {idx + 1}")
            else:
                print(f"No result generated for review {idx + 1}")
        except Exception as e:
            print(f"Error processing review {idx + 1}: {e}")
            continue
    
    print("\nAll reviews processed successfully!")


if __name__ == "__main__":
    main()