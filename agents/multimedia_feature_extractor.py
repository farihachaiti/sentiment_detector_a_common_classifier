from typing import Annotated
from PIL import Image
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.prebuilt import create_react_agent, InjectedState
from langgraph.graph import StateGraph, START, MessagesState, END
from langgraph.types import Command
from langchain_core.runnables import RunnableConfig
from agents.base_agent import BaseAgent, CustomState
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from schemas.prompts import SUPERVISOR_PROMPT, VER_GENERATOR_PROMPT, MULTIMEDIA_FEATURE_EXTRACTOR_PROMPT
from schemas.role import Role
from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable
from typing import Optional, Dict
from langchain_core.messages import ToolMessage
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import AutoModelForVision2Seq, LlavaOnevisionForConditionalGeneration, LlavaForConditionalGeneration
import torch
from schemas.role import Role
from peft import LoraConfig, get_peft_model, TaskType
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import LlavaForConditionalGeneration, LlavaForConditionalGeneration
from transformers import pipeline, AutoTokenizer
import os
from dotenv import load_dotenv
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
#from vllm import LLM, SamplingParams
load_dotenv()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
class MultiMediaFeatureExtractorAgent(BaseAgent):
    def __init__(self, config: Optional[RunnableConfig] = None, state: CustomState = None):
         # Initialize with a dummy runnable if none provided
        
        self.state = state

        self.config = config # Identity function as default runnable
       
        self.tools = None
        self.prompt = None
        self.vlm_model = None
        self.vlm_tokenizer = None
        self.vlm_processor = None


    def __call__(self, agent_name: str, state: CustomState, config: RunnableConfig, is_react_agent: bool = True, model=None, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type=None):
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")
        
        self.tools = []
        self.prompt = MULTIMEDIA_FEATURE_EXTRACTOR_PROMPT    
        self.vlm_tokenizer = vlm_tokenizer
        self.vlm_processor = vlm_processor
        self.vlm_model = vlm_model
        #print("HUMMMMMMMMMMMMMMMMMMM",self.vlm_model) 
        # Compile the agent and get the response
        response = self.compile_agent(state)

        
        # Return the response as a dictionary
        return {
            "messages": [AIMessage(content=response.get("content", "")) if isinstance(response.get("content", ""), str) else str(response.get("content", ""))]
        }
        
    def compile_agent(self, state: CustomState):
        
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")
       
        torch.cuda.empty_cache()

        device = next(self.vlm_model.parameters()).device  # Get the actual device the model is on
        # Prepare conversation with all images
        conversation = [{
            "role": "user",
            "content": [{"type": "text", "text": self.prompt}]
        }]
        
        # Handle case where review_images is None or empty
        if (not self.state.get("review_images") or not isinstance(self.state.get("review_images"), list) or len(self.state.get("review_images")) <= 0) and (not self.state.get("review_videos") or not isinstance(self.state.get("review_videos"), list) or len(self.state.get("review_videos")) <= 0):
            print("No multimedia provided")
            history = {
                "history": {
                    "prompt": [
                        HumanMessage(content=self.prompt),
                    ],
                    "name": "multimedia_feature_extractor_agent",
                    "role": Role.MULTIMEDIA_FEATURE_EXTRACTOR,
                    "tools": [],
                    "messages": AIMessage(content=""),
                }   
            }
            
            # Then update the agent history
            self.state = super().add_agent_history("multimedia_feature_extractor_agent", history)
            return {
                "next_agent": "ver_generator_agent",
                "content": ""
            }
        
        # Add all images to the conversation
        #images = []
        if self.state.get("review_images") and isinstance(self.state.get("review_images"), list) and len(self.state.get("review_images")) > 0:
            for img_path in self.state["review_images"]:
                if not img_path or not isinstance(img_path, str):
                    print(f"Warning: Invalid image path: {img_path}")
                    continue
                
                try:
                    with Image.open(img_path) as img:
                        # Convert image to RGB and resize
                        image = img.convert("RGB").resize((224, 224))
                        #images.append(image)
                        # Add image to conversation
                        conversation[0]["content"].append({"type": "image", "image": image})
                except Exception as e:
                    print(f"Warning: Could not process image {img_path}: {str(e)}")        

        if self.state.get("review_videos") and isinstance(self.state.get("review_videos"), list) and len(self.state.get("review_videos")) > 0:
            for video_path in self.state["review_videos"]:
                if not video_path or not isinstance(video_path, str):
                    print(f"Warning: Invalid video path: {video_path}")
                    continue
                
                try:
                    # Add video to conversation
                    conversation[0]["content"].append({"type": "video", "video": video_path})
                except Exception as e:
                    print(f"Warning: Could not process video {video_path}: {str(e)}")
        # Process all images in a single conversation
        with torch.no_grad():
            text = self.vlm_processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs, video_kwargs = self.prepare_inputs_for_vllm(conversation, self.vlm_processor)
            # Process all images at once
            '''inputs = self.vlm_processor(
                images=images,
                text=prompt,
                truncation=True,
                max_length=10000,
                return_tensors='pt',
                padding=True
            )'''
            inputs = self.vlm_processor(
                text=text,
                images=None if image_inputs is None else image_inputs,
                videos=None if video_inputs is None else video_inputs,
                video_metadata=None if video_inputs is None else video_inputs,  # depending on API
                return_tensors="pt",
                do_resize=False,
                truncation=True,
                max_length=10000,
                **(video_kwargs or {})
            ).to(self.vlm_model.device)
            # Ensure all input tensors are on the same device as the model
            model_device = next(self.vlm_model.parameters()).device

            with torch.cuda.amp.autocast():
                output = self.vlm_model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    length_penalty=0.5,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                    pad_token_id=self.vlm_tokenizer.pad_token_id,
                    #attention_mask=processed_inputs.get('attention_mask')
                )
        
            text_output = self.vlm_processor.decode(output[0][2:], skip_special_tokens=True)
            if "assistant" in text_output:
                text_output = text_output.split("assistant")[-1].strip()
            else:
                text_output = text_output.strip()
            
        # Process and validate the AI message
        try:
            ai_message_parts = text_output.split("assistant")
            if len(ai_message_parts) < 1:
                raise ValueError("No AI response found in the output")
            
            ai_message = ai_message_parts[-1].strip()
            
            if not ai_message or len(ai_message) == 0:
                raise ValueError("AI response is too short or empty")
            
            original_review = self.state["review_text"]
            if ai_message == original_review.strip():
                raise ValueError("AI response is too similar to the original review")
            
            valid_ai_message = ai_message
        
        except Exception as e:
            print(f"Warning: Error processing AI response: {str(e)}")
            valid_ai_message = None
        
        history = {
            "history": {
                "prompt": [
                    HumanMessage(content=self.prompt),
                ],
                "name": "multimedia_feature_extractor_agent",
                "role": Role.MULTIMEDIA_FEATURE_EXTRACTOR,
                "tools": [],
                "messages": AIMessage(content=valid_ai_message),
            }   
        }
        
        # Then update the agent history
        self.state = super().add_agent_history("multimedia_feature_extractor_agent", history)
        
        # Ensure image_description is still set after state update
        self.state = super().update_multimedia_description(valid_ai_message)
        print("IMAGEEEEEEEEEEHISTORYYYYYYYYY", valid_ai_message)

        if valid_ai_message:
            return {
                "next_agent": "ver_generator_agent",
                "content": valid_ai_message  # Use the validated message
            }
        else:
            error_msg = "Failed to generate a valid multimedia description. "
            error_msg += "This might be due to an issue with the media format, content, or the model's response. "
            error_msg += "Please try again with a different media or check the input format."
            raise ValueError(error_msg)

    def prepare_inputs_for_vllm(self, messages, processor):

        # qwen_vl_utils 0.0.14+ reqired
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            image_patch_size=processor.image_processor.patch_size,
            return_video_kwargs=True,
            return_video_metadata=True
        )

        return image_inputs, video_inputs, video_kwargs



