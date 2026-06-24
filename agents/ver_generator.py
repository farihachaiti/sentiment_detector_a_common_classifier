from typing import Annotated
from PIL import Image
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.prebuilt import create_react_agent, InjectedState
from langgraph.graph import StateGraph, START, MessagesState, END
from langgraph.types import Command
from langchain_core.runnables import RunnableConfig
from agents.base_agent import BaseAgent, CustomState
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from schemas.prompts import VER_GENERATOR_PROMPT, VER_GENERATOR_PROMPT3
from schemas.role import Role
from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable
from typing import Optional, Dict
from langchain_core.messages import ToolMessage
from transformers import AutoProcessor, BitsAndBytesConfig, AutoTokenizer
from transformers import LlavaOnevisionForConditionalGeneration, LlavaForConditionalGeneration
import torch
from schemas.role import Role
import re
import os
from qwen_vl_utils import process_vision_info
from dotenv import load_dotenv
load_dotenv()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#device = "cpu"

class VerGeneratorAgent(BaseAgent):
    def __init__(self, config: RunnableConfig, state: CustomState):
         # Initialize with a dummy runnable if none provided
        self.state = state
        self.config = config # Identity function as default runnable
       
        self.tools = None
        self.prompt = None
        self.vlm_model = None      
        self.vlm_tokenizer = None
        self.vlm_processor = None
        self.classification_type = None


    def __call__(self, agent_name: str, state: CustomState, config: RunnableConfig, is_react_agent: bool = True, model=None, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type=None):
        self.state = state
        human_response = self.state.get("HumanResponse")
      
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")
        self.tools = []
        self.vlm_tokenizer = vlm_tokenizer
        self.vlm_processor = vlm_processor
        self.vlm_model = vlm_model
        self.classification_type = classification_type
        pm = None
        if self.classification_type == "complaint":
            pm = VER_GENERATOR_PROMPT
        else:
            pm = VER_GENERATOR_PROMPT3

        agent_history = self.state["agents"].get("ver_generator_agent", {}).get("history", {})
        if agent_history:
            print("HUMMMMMMMMMMMMMMMMMMMMAAAAAAAAAAAAAAAANNNNNNNNN1", self.state)
            print("HUMMMMMMMMMMMMMMMMMMMMAAAAAAAAAAAAAAAANNNNNNNNN2", self.state["agents"]["ver_generator_agent"]["history"]["messages"])
            self.state["agents"]["ver_generator_agent"]["history"]["updated_prompt"] = pm.format(text=self.state['review_text'], image=self.state.get("review_images"), video=self.state.get("review_videos")) + "\n\n" + "Your written review: " + self.state["agents"]["ver_generator_agent"]["history"]["messages"].content.strip() + " was not perfect enough. Not changing it, Include important points focusing on the following Important notes:\n\n" + human_response.content.strip() + "\n\n" + "Rewritten review:"
            self.prompt = self.state["agents"]["ver_generator_agent"]["history"]["updated_prompt"]
        else:
            self.prompt = pm.format(text=f"{self.state['review_id']}.  " + f"{self.state['review_text']}", image=self.state.get("review_images"), video=self.state.get("review_videos"))  

        # Compile the agent and get the response
        response = self.compile_agent(state)

        # Return the response as a dictionary
        return {
            "messages": [AIMessage(content=response.get("content", "") if isinstance(response.get("content", ""), str) else str(response.get("content", "")))]
        }
        
    def compile_agent(self, state: CustomState):
        
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")
        print("review_images", self.state.get("review_images"))
        torch.cuda.empty_cache()
 
        # Initialize model and processor once
        #model_id = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf" 
        device = next(self.vlm_model.parameters()).device 
   
        device = next(self.vlm_model.parameters()).device
        if not self.state.get("review_text") and not self.state.get("review_id"):
            history = {
                "history": {
                    "prompt": [
                        SystemMessage(content=self.prompt),
                    ],
                    "name": "ver_generator_agent",
                    "role": Role.VER_GENERATOR,
                    "tools": [],
                    "messages": AIMessage(content=""),
                }   
            }

            # Add to agent history
            super().add_agent_history("ver_generator_agent", history)
            return {
                
                "next_agent": "judge_agent",
                "content": ""  # Use the validated message
            }

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt + "\n\n" + f"Original Utterance: {self.state['review_text']}"},
                ],
            },
        ]
 
        # Add all images to the user's content in the conversation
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
            # Prepare the conversation for the model
            text = self.vlm_processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            
            # Get image and video inputs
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
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.vlm_tokenizer.pad_token_id,
                    eos_token_id=self.vlm_tokenizer.eos_token_id,
                )
            
            # Decode the output
            text_output = self.vlm_processor.decode(output[0], skip_special_tokens=True)
            if "assistant" in text_output:
                text_output = text_output.split("assistant")[-1].strip()
            else:
                text_output = text_output.strip()
            print("TEXTOUTPUT", f"Original review: {self.state['review_id']}.  " + f"{self.state['review_text']}")
            print("TEXTOUTPUT", text_output)
        

        try:
            # Split by 'assistant' and get the last part, which should be the AI's response
            # Match 'Revised' or 'Rewritten' only when capitalized and at start of string or after newline
            '''ai_message_parts = re.split(
                r'(?i)(?:Revised review|Revised Version|Revised Review|revised review|rewritten review|Rewritten Review|Rewritten review)\s*',
                text_output
            )  

            if len(ai_message_parts) < 1:
                raise ValueError("No AI response found in the output")
            if len(ai_message_parts) > 1:
                ai_message = ai_message_parts[-1].strip() 
            else:
                ai_message = ai_message_parts[0].strip()
    
            # Validate that the AI message is meaningful and not just whitespace
            if not ai_message or len(ai_message) == 0:  # Assuming a reasonable minimum length for a valid response
                raise ValueError("AI response is too short or empty")
                
            # Check if the response is too similar to the original review (if available)
            original_review = self.state["review_text"]
            if ai_message == original_review.strip():
                raise ValueError("AI response is too similar to the original review")'''
            
            # If we get here, the message seems valid
            valid_ai_message = text_output
            #valid_ai_message = ai_message
            
        except Exception as e:
            # Fallback to a default message if there's any issue
            print(f"Warning: Error processing AI response: {str(e)}")
            valid_ai_message = None

      
        # Create history entry without storing the model
        # Get the existing history or create a new one if it doesn't exist
        if "ver_generator_agent" in self.state["agents"] and "history" in self.state["agents"]["ver_generator_agent"]:
            # Update existing history
            if 'iterator' in self.state and self.state["iterator"] >= 2:
                self.state["agents"]["ver_generator_agent"]["history"]["second_last_updated_message"] = self.state["agents"]["ver_generator_agent"]["history"]["last_updated_message"]
            #if 'iterator' in self.state and self.state["iterator"] == 1: 
            self.state["agents"]["ver_generator_agent"]["history"]["last_updated_message"] = self.state["agents"]["ver_generator_agent"]["history"]["messages"]
            self.state["agents"]["ver_generator_agent"]["history"]["messages"] = AIMessage(content=valid_ai_message)
            self.state["agents"]["ver_generator_agent"]["history"]["final_updated_message"] = AIMessage(content=valid_ai_message)
            
            
        else:
            history = {
                "history": {
                    "prompt": [
                        SystemMessage(content=self.prompt),
                    ],
                    "name": "ver_generator_agent",
                    "role": Role.VER_GENERATOR,
                    "tools": [],
                    "messages": AIMessage(content=valid_ai_message),
                }   
            }

            # Add to agent history
            super().add_agent_history("ver_generator_agent", history)
        print("NEWWWWWWWWWWWWWWWWWWWWWWWWW", valid_ai_message)
        #print("NEWWWWWWWWWWWWWWWWWWWWWWWWW", self.state["messages"]["agents"])
        # Return the result structure expected by the state graph
       
        if valid_ai_message:
            return {
                "next_agent": "judge_agent",
                "content": valid_ai_message  # Use the validated message
            }
        else:
            error_msg = "Failed to generate a valid VER. "
            error_msg += "This might be due to an issue with the image format, content, or the model's response. "
            error_msg += "Please try again with a different image or check the input format."
            raise ValueError(error_msg)


    def prepare_inputs_for_vllm(self, messages, processor):

        # qwen_vl_utils 0.0.14+ reqired
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            image_patch_size=processor.image_processor.patch_size,
            return_video_kwargs=True,
            return_video_metadata=True
        )
        print(f"video_kwargs: {video_kwargs}")

        mm_data = {}
        if image_inputs is not None:
            mm_data['image'] = image_inputs
        if video_inputs is not None:
            mm_data['video'] = video_inputs

        return image_inputs, video_inputs, video_kwargs

