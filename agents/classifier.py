from typing import Annotated, Callable
from langchain_core.tools import BaseTool, tool as create_tool
from PIL import Image
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.prebuilt import create_react_agent, InjectedState
from langgraph.graph import StateGraph, START, MessagesState, END
from langgraph.types import Command
from langgraph.prebuilt.interrupt import (
    ActionRequest,
    HumanInterrupt,
    HumanInterruptConfig,
    HumanResponse,
)
from langchain_core.runnables import RunnableConfig
from agents.base_agent import BaseAgent, CustomState
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from schemas.prompts import COMPLAINT_CLASSIFIER_PROMPT2, SENTIMENT_CLASSIFIER_PROMPT, SENTIMENT_CLASSIFIER_PROMPT2, SARCASM_CLASSIFIER_PROMPT2, HUMOR_CLASSIFIER_PROMPT2, OFFENSE_CLASSIFIER_PROMPT, MOTIVATION_CLASSIFIER_PROMPT, OVERALL_HUMOR_CLASSIFIER_PROMPT, OVERALL_HUMOR_CLASSIFIER_PROMPT2
from schemas.role import Role
from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable
from typing import Optional, Dict
from langchain_core.messages import ToolMessage
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import LlavaOnevisionForConditionalGeneration
import torch
from schemas.role import Role
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
import json
import numpy as np
import os
from dotenv import load_dotenv
from scripts.functions import extract_classification
import re
load_dotenv()



class ClassifierAgent(BaseAgent):
    def __init__(self, config: Optional[RunnableConfig] = None, state: Optional[CustomState] = None):
         # Initialize with a dummy runnable if none provided
        
        self.state = state        
        self.config = config # Identity function as default runnable
       
        self.tools = None
        self.prompt = None
        self.classification_type = None


    def __call__(self, agent_name: str, state: CustomState, config: RunnableConfig, is_react_agent: bool = True, model=None, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type="sentiment"):
 
        llm = model
        
        self.tools = []
        self.classification_type = classification_type
        
     
        self.runnable = super().__call__(agent_name, state, config, is_react_agent=True, model=llm, vlm_tokenizer=None, vlm_processor=None, vlm_model=None)

        self.generated_ver = self.state["agents"]["ver_generator_agent"]['history']['messages'].content if hasattr(self.state["agents"]["ver_generator_agent"]['history']['messages'], 'content') else str(self.state["agents"]["ver_generator_agent"]['history']['messages'])
 

        if classification_type == "humor_intensity_level":
            self.prompt = HUMOR_INTENSITY_LEVEL_CLASSIFIER_PROMPT.format(generated_ver=self.generated_ver)
        elif classification_type == "sentiment":
            self.prompt = SENTIMENT_CLASSIFIER_PROMPT.format(generated_ver=self.generated_ver)
        elif classification_type == "humor":
            self.prompt = HUMOR_CLASSIFIER_PROMPT2.format(generated_ver=self.generated_ver)
        elif classification_type == "sarcasm":
            self.prompt = SARCASM_CLASSIFIER_PROMPT2.format(generated_ver=self.generated_ver)
        elif classification_type == "offense":
            self.prompt = OFFENSE_CLASSIFIER_PROMPT.format(generated_ver=self.generated_ver)
        elif classification_type == "motivation":
            self.prompt = MOTIVATION_CLASSIFIER_PROMPT.format(generated_ver=self.generated_ver)
        elif classification_type == "overall_humor":
            self.prompt = OVERALL_HUMOR_CLASSIFIER_PROMPT2.format(generated_ver=self.generated_ver)
        elif classification_type == "complaint":
            self.prompt = COMPLAINT_CLASSIFIER_PROMPT2.format(generated_ver=self.generated_ver)
        response = self.compile_agent(state)
        print("dddddddddddd", response)
        #print(self.state)           
        # Return the response as a dictionary
        return {
            "messages": [AIMessage(content=response.get("content", "") if isinstance(response.get("content", ""), str) else str(response.get("content", "")))]
        }
        
    def compile_agent(self, state):

        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")
        
        if self.generated_ver and len(self.generated_ver) > 0:
            '''messages = [
                {
                    "role": "system",
                    "content": self.prompt,
                },
                {
                    "role": "user",
                    "content": self.prompt + f"Review: {self.state['review_id']}.  " + f"{self.generated_ver}",
                    #"content": f"{self.generated_ver}",
                }
            ]
            if "final_judge_agent" in self.state["agents"] and "history" in self.state["agents"]["final_judge_agent"]:
                messages = [
                    {
                        "role": "user",
                        "content": self.prompt + "\n" + "Your previous Response: Rejected. Change your previous Complaint Detector Response." + "\n" + "Final Judge Response: " + self.state["agents"]["final_judge_agent"]["history"]["messages"].content + "\n" + f"Review: {self.state['review_id']}.  " + f"{self.generated_ver}",
                        #"content": f"{self.generated_ver}",
                    }
                ]
            else:'''
            messages = [
                {
                    "role": "user",
                    "content": self.prompt + f"Text to classify: {self.generated_ver}",
                    #"content": f"{self.generated_ver}",
                }
            ]
            torch.cuda.empty_cache()
            with torch.no_grad():
                response = self.runnable.invoke(
                    {"messages": messages},
                    config=self.config
                )
            torch.cuda.empty_cache()
        
        else:
            if self.classification_type == "sentiment":

                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Neutral"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                self.state["classifierResponse"] = AIMessage(content="Neutral")
                return {
                    "next_agent": END,
                    "content": "Neutral"
                }
            elif self.classification_type == "humor":
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not_Humorous"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                self.state["classifierResponse"] = AIMessage(content="Not_Humorous")
                return {
                    "next_agent": END,
                    "content": "Not_Humorous"
                }
            elif self.classification_type == "humor_intensity_level":
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Funny"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                self.state["classifierResponse"] = AIMessage(content="Funny")
                return {
                    "next_agent": END,
                    "content": "Funny"
                }
            elif self.classification_type == "sarcasm":
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not _Sarcastic"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                self.state["classifierResponse"] = AIMessage(content="Not_Sarcastic")
                return {
                    "next_agent": END,
                    "content": "Not_Sarcastic"
                }
            elif self.classification_type == "offense":
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Offensive"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                self.state["classifierResponse"] = AIMessage(content="Offensive")
                return {
                    "next_agent": END,
                    "content": "Offensive"
                }
            elif self.classification_type == "motivation":
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Motivational"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                self.state["classifierResponse"] = AIMessage(content="Motivational")
                return {
                    "next_agent": END,
                    "content": "Motivational"
                }
            elif self.classification_type == "overall_humor":
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not_Humorous, Not_Sarcastic, Offensive, Motivational"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                self.state["classifierResponse"] = AIMessage(content="Not_Humorous, Not_Sarcastic, Offensive, Motivational")
                return {
                    "next_agent": END,
                    "content": "Not_Humorous, Not_Sarcastic, Offensive, Motivational"
                }
            elif self.classification_type == "complaint":
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Non-Complaint"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                self.state["classifierResponse"] = AIMessage(content="Non-Complaint")
                return {
                    "next_agent": END,
                    "content": "Non-Complaint"
                }
        #print("Response: ", response)   
        response_content = response['messages'][1].content if hasattr(response['messages'][1], 'content') else str(response['messages'][1])
        print("Response: ", response['messages'])
        classification = response_content.strip().split('Reasoning:')[0].strip() # Get the first line
        #classification = first_line.replace('Classification:', '').strip() 

        if self.classification_type == "sentiment":
            if 'Neutral' in classification and 'Positive' not in classification and 'Negative' not in classification:
                self.state["classifierResponse"] = AIMessage(content="Neutral")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Neutral"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Neutral"
                }
            
            elif 'Positive' in classification and 'Neutral' not in classification and 'Negative' not in classification:
                self.state["classifierResponse"] = AIMessage(content="Positive")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Positive"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Positive"
                }
            elif 'Negative' in classification and 'Neutral' not in classification and 'Positive' not in classification:
                self.state["classifierResponse"] = AIMessage(content="Negative")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Negative"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Negative"
                }
            else:
                # Ensure response_content is a string and not None
                if not isinstance(response_content, str):
                    response_content = str(response_content or "")
                    
                try:
                    classification = extract_classification(response_content, "sentiment")
                    
                    
                    # Update state with the classification
                
                    self.state["classifierResponse"] = AIMessage(content=classification)
                    
                    # Log history
                    history = {
                        "history": {
                            "prompt": [HumanMessage(content=self.prompt)],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content=classification),
                        }
                    }
                    super().add_agent_history("classifier_agent", history)
                    
                    return {
                        "next_agent": END,
                        "content": classification
                    }
                    
                except Exception as e:
                    print(f"Error in classification: {str(e)}")
                    # Default to Neutral in case of any error
                    history = {
                        "history": {
                            "prompt": [
                                HumanMessage(content=self.prompt),
                            ],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content="Neutral"),
                        }   
                    }

            
                    super().add_agent_history("classifier_agent", history)
                    return {
                            "next_agent": END,
                            "content": "Neutral"
                        }
        elif self.classification_type == "humor_intensity_level":
            if ' Funny' in classification:
                self.state["classifierResponse"] = AIMessage(content="Funny")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Funny"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Funny"
                }
            
            elif 'Very_Funny' in classification:
                self.state["classifierResponse"] = AIMessage(content="Very_Funny")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Very_Funny"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Very_Funny"
                }
            elif 'Not_Funny' in classification:
                self.state["classifierResponse"] = AIMessage(content="Not_Funny")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not_Funny"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Not_Funny"
                }
            elif 'Hilarious' in classification:
                self.state["classifierResponse"] = AIMessage(content="Hilarious")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Hilarious"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Hilarious"
                }
            else:
                # Ensure response_content is a string and not None
                if not isinstance(response_content, str):
                    response_content = str(response_content or "")
                    
                try:
                    classification = extract_classification(response_content)
                    
                    
                    # Update state with the classification
                
                    self.state["classifierResponse"] = AIMessage(content=classification)
                    
                    # Log history
                    history = {
                        "history": {
                            "prompt": [HumanMessage(content=self.prompt)],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content=classification),
                        }
                    }
                    super().add_agent_history("classifier_agent", history)
                    
                    return {
                        "next_agent": END,
                        "content": classification
                    }
                    
                except Exception as e:
                    print(f"Error in classification: {str(e)}")
                    # Default to Neutral in case of any error
                    history = {
                        "history": {
                            "prompt": [
                                HumanMessage(content=self.prompt),
                            ],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content="Hilarious"),
                        }   
                    }

        
                    super().add_agent_history("classifier_agent", history)
                    return {
                            "next_agent": END,
                            "content": "Hilarious"
                        }
        elif self.classification_type == "humor":
                    
            if 'Humorous' in classification and 'Not_Humorous' not in classification:
                self.state["classifierResponse"] = AIMessage(content="Humorous")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Humorous"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Humorous"
                }

            elif 'Not_Humorous' in classification:
                self.state["classifierResponse"] = AIMessage(content="Not_Humorous")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not_Humorous"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Not_Humorous"
                }
            else:
                # Ensure response_content is a string and not None
                if not isinstance(response_content, str):
                    response_content = str(response_content or "")
                    
                try:
                    classification = extract_classification(response_content, "humor")
                    
                    
                    # Update state with the classification
                
                    self.state["classifierResponse"] = AIMessage(content=classification)
                    
                    # Log history
                    history = {
                        "history": {
                            "prompt": [HumanMessage(content=self.prompt)],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content=classification),
                        }
                    }
                    super().add_agent_history("classifier_agent", history)
                    
                    return {
                        "next_agent": END,
                        "content": classification
                    }
                    
                except Exception as e:
                    print(f"Error in classification: {str(e)}")
                    # Default to Neutral in case of any error
                    history = {
                        "history": {
                            "prompt": [
                                HumanMessage(content=self.prompt),
                            ],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content="Not_Humorous"),
                        }   
                    }

        
                    super().add_agent_history("classifier_agent", history)
                    return {
                        "next_agent": END,
                        "content": "Not_Humorous"
                    }
        elif self.classification_type == "sarcasm":
                    
            if 'Sarcastic' in classification and 'Not_Sarcastic' not in classification:
                self.state["classifierResponse"] = AIMessage(content="Sarcastic")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Sarcastic"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Sarcastic"
                }

            elif 'Not_Sarcastic' in classification:
                self.state["classifierResponse"] = AIMessage(content="Not_Sarcastic")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not_Sarcastic"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Not_Sarcastic"
                }
            else:
                # Ensure response_content is a string and not None
                if not isinstance(response_content, str):
                    response_content = str(response_content or "")
                    
                try:
                    classification = extract_classification(response_content, "sarcasm")
                    
                    
                    # Update state with the classification
                
                    self.state["classifierResponse"] = AIMessage(content=classification)
                    
                    # Log history
                    history = {
                        "history": {
                            "prompt": [HumanMessage(content=self.prompt)],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content=classification),
                        }
                    }
                    super().add_agent_history("classifier_agent", history)
                    
                    return {
                        "next_agent": END,
                        "content": classification
                    }
                    
                except Exception as e:
                    print(f"Error in classification: {str(e)}")
                    # Default to Neutral in case of any error

                    history = {
                        "history": {
                            "prompt": [
                                HumanMessage(content=self.prompt),
                            ],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content="Not_Sarcastic"),
                        }   
                    }

        
                    super().add_agent_history("classifier_agent", history)
                    return {
                        "next_agent": END,
                        "content": "Not_Sarcastic"
                    }
        elif self.classification_type == "offense":
                    
            if 'Offensive' in classification and 'Not_Offensive' not in classification:
                self.state["classifierResponse"] = AIMessage(content="Offensive")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Offensive"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Offensive"
                }

            elif 'Not_Offensive' in classification:
                self.state["classifierResponse"] = AIMessage(content="Not_Offensive")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not_Offensive"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Not_Offensive"
                }
            else:
                # Ensure response_content is a string and not None
                if not isinstance(response_content, str):
                    response_content = str(response_content or "")
                    
                try:
                    classification = extract_classification(response_content, "offense")
                    
                    
                    # Update state with the classification
                
                    self.state["classifierResponse"] = AIMessage(content=classification)
                    
                    # Log history
                    history = {
                        "history": {
                            "prompt": [HumanMessage(content=self.prompt)],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content=classification),
                        }
                    }
                    super().add_agent_history("classifier_agent", history)
                    
                    return {
                        "next_agent": END,
                        "content": classification
                    }
                    
                except Exception as e:
                    print(f"Error in classification: {str(e)}")
                    # Default to Neutral in case of any error
                    history = {
                        "history": {
                            "prompt": [
                                HumanMessage(content=self.prompt),
                            ],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content="Not_Offensive"),
                        }   
                    }

        
                    super().add_agent_history("classifier_agent", history)
                    return {
                        "next_agent": END,
                        "content": "Not_Offensive"
                    }
        elif self.classification_type == "motivation":
                    
            if 'Motivational' in classification and 'Not_Motivational' not in classification:
                self.state["classifierResponse"] = AIMessage(content="Motivational")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Motivational"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Motivational"
                }

            elif 'Not_Motivational' in classification:
                self.state["classifierResponse"] = AIMessage(content="Not_Motivational")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not_Motivational"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Not_Motivational"
                }
            else:
                # Ensure response_content is a string and not None
                if not isinstance(response_content, str):
                    response_content = str(response_content or "")
                    
                try:
                    classification = extract_classification(response_content, "motivation")
                    
                    
                    # Update state with the classification
                
                    self.state["classifierResponse"] = AIMessage(content=classification)
                    
                    # Log history
                    history = {
                        "history": {
                            "prompt": [HumanMessage(content=self.prompt)],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content=classification),
                        }
                    }
                    super().add_agent_history("classifier_agent", history)
                    
                    return {
                        "next_agent": END,
                        "content": classification
                    }
                    
                except Exception as e:
                    print(f"Error in classification: {str(e)}")
                    # Default to Neutral in case of any error
                    history = {
                        "history": {
                            "prompt": [
                                HumanMessage(content=self.prompt),
                            ],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content="Motivational"),
                        }   
                    }

    
                    super().add_agent_history("classifier_agent", history)
                    return {
                        "next_agent": END,
                        "content": "Motivational"
                    }
        elif self.classification_type == "complaint":
                    
            if 'Complaint' in classification and 'Non-Complaint' not in classification:
                self.state["classifierResponse"] = AIMessage(content="Complaint")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Complaint"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Complaint"
                }

            elif 'Non-Complaint' in classification:
                self.state["classifierResponse"] = AIMessage(content="Non-Complaint")
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Non-Complaint"),
                    }   
                }

    
                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": "Non-Complaint"
                }
            else:
                # Ensure response_content is a string and not None
                if not isinstance(response_content, str):
                    response_content = str(response_content or "")
                    
                try:
                    classification = extract_classification(response_content, "complaint")
                    
                    
                    # Update state with the classification
                
                    self.state["classifierResponse"] = AIMessage(content=classification)
                    
                    # Log history
                    history = {
                        "history": {
                            "prompt": [HumanMessage(content=self.prompt)],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content=classification),
                        }
                    }
                    super().add_agent_history("classifier_agent", history)
                    
                    return {
                        "next_agent": END,
                        "content": classification
                    }
                    
                except Exception as e:
                    print(f"Error in classification: {str(e)}")
                    # Default to Neutral in case of any error
                    history = {
                        "history": {
                            "prompt": [
                                HumanMessage(content=self.prompt),
                            ],
                            "name": "classifier_agent",
                            "role": Role.CLASSIFIER,
                            "tools": [],
                            "messages": AIMessage(content="Non-Complaint"),
                        }   
                    }

    
                    super().add_agent_history("classifier_agent", history)
                    return {
                        "next_agent": END,
                        "content": "Non-Complaint"
                    }
        elif self.classification_type == "overall_humor":
            final_response = ""
            # Parse the numeric classification (1,1,1,0 format)
            try:
                # Extract the first four digits from the response
                pattern = r'(\d),?\s*(\d),?\s*(\d),?\s*(\d)'
                digits = re.findall(pattern, response_content)

                digits = [d for tup in digits for d in tup if d]

                print("Digits:", digits)

                if len(digits) >= 4:
                    humor = "Humorous" if digits[0] == '1' else "Not_Humorous"
                    sarcasm = "Sarcastic" if digits[1] == '1' else "Not_Sarcastic"
                    offense = "Offensive" if digits[2] == '1' else "Not_Offensive"
                    motivation = "Motivational" if digits[3] == '1' else "Not_Motivational"
                    
                    final_response = f"{humor}, {sarcasm}, {offense}, {motivation}"
                    print("Classification2: ", final_response)
                elif not digits or len(digits) < 4:
                    # Fallback to old format if parsing fails
                    print("Classification: ", response_content)
                    pattern = r'(?:HUMOR CLASSIFICATION|SARCASM DETECTION|OFFENSE ASSESSMENT|MOTIVATION ANALYSIS):?\s*(\d)'
                    digits_cat = re.findall(pattern, response_content)
                    print("Digits:", digits_cat)
                    if len(digits_cat) >= 4:
                        humor = "Humorous" if digits_cat[0] == '1' else "Not_Humorous"
                        sarcasm = "Sarcastic" if digits_cat[1] == '1' else "Not_Sarcastic"
                        offense = "Offensive" if digits_cat[2] == '1' else "Not_Offensive"
                        motivation = "Motivational" if digits_cat[3] == '1' else "Not_Motivational"
                        
                        final_response = f"{humor}, {sarcasm}, {offense}, {motivation}"
                        print("Classification3: ", final_response)
                    elif not digits_cat or len(digits_cat) < 4:
                        try:
                            if 'Humorous' in response_content and 'Not_Humorous' not in response_content:
                                final_response += "Humorous" + ", "
                            elif 'Not_Humorous' in response_content:
                                final_response += "Not_Humorous" + ", "
                            if 'Sarcastic' in response_content and 'Not_Sarcastic' not in response_content:
                                final_response += "Sarcastic" + ", "
                            elif 'Not_Sarcastic' in response_content:
                                final_response += "Not_Sarcastic" + ", "
                            if 'Offensive' in response_content and 'Not_Offensive' not in response_content:
                                final_response += "Offensive" + ", "
                            elif 'Not_Offensive' in response_content:
                                final_response += "Not_Offensive" + ", "
                            if 'Motivational' in response_content and 'Not_Motivational' not in response_content:
                                final_response += "Motivational"
                            elif 'Not_Motivational' in response_content:
                                final_response += "Not_Motivational"#
                            else:
                                final_response = None
                        
                            if final_response is None:
                                raise ValueError("Classification returned None")
                            return {
                                "next_agent": END,
                                "content": final_response
                            }
                        except Exception as e:
                            print(f"Error in classification: {str(e)}")
                            self.state["classifierResponse"] = AIMessage(content="Not_Humorous, Not_Sarcastic, Offensive, Motivational")
                            history = {
                                "history": {
                                    "prompt": [
                                        HumanMessage(content=self.prompt),
                                    ],
                                    "name": "classifier_agent",
                                    "role": Role.CLASSIFIER,
                                    "tools": [],
                                    "messages": AIMessage(content="Not_Humorous, Not_Sarcastic, Offensive, Motivational"),
                                }   
                            }


                            super().add_agent_history("classifier_agent", history)
                            return {
                                "next_agent": END,
                                "content": "Not_Humorous, Not_Sarcastic, Offensive, Motivational"
                            }
                else:
                    classification = None
                    # Ensure response_content is a string and not None
                    if not isinstance(response_content, str):
                        response_content = str(response_content or "")
                    print("Response Content:1", response_content)  
                    try:
                        classification = extract_classification(response_content, "overall_humor")
                        
                        print("Classification:2", classification)  # Add this line for debugging
                        # Update state with the classification
                    
                        self.state["classifierResponse"] = AIMessage(content=classification)
                        
                        # Log history
                        history = {
                            "history": {
                                "prompt": [HumanMessage(content=self.prompt)],
                                "name": "classifier_agent",
                                "role": Role.CLASSIFIER,
                                "tools": [],
                                "messages": AIMessage(content=classification),
                            }
                        }
                        super().add_agent_history("classifier_agent", history)
                        
                        return {
                            "next_agent": END,
                            "content": classification
                        }
                    except Exception as e:
                        print(f"Error in classification: {str(e)}")

                        self.state["classifierResponse"] = AIMessage(content="Not_Humorous, Not_Sarcastic, Offensive, Motivational")
                        
                        # Log history
                        history = {
                            "history": {
                                "prompt": [HumanMessage(content=self.prompt)],
                                "name": "classifier_agent",
                                "role": Role.CLASSIFIER,
                                "tools": [],
                                "messages": AIMessage(content="Not_Humorous, Not_Sarcastic, Offensive, Motivational"),
                            }
                        }
                        super().add_agent_history("classifier_agent", history)
                        # Default to Neutral in case of any error
                        return {
                            "next_agent": END,
                            "content": "Not_Humorous, Not_Sarcastic, Offensive, Motivational"
                        }
                
                self.state["classifierResponse"] = AIMessage(content=final_response)
                history = {
                    "history": {
                        "prompt": [
                            HumanMessage(content=self.prompt),
                        ],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content=final_response),
                    }   
                }


                super().add_agent_history("classifier_agent", history)
                return {
                    "next_agent": END,
                    "content": final_response
                }
                
            except Exception as e:
                print(f"Error in classification: {str(e)}")
                # Default to Neutral in case of any error

                self.state["classifierResponse"] = AIMessage(content="Not_Humorous, Not_Sarcastic, Offensive, Motivational")

                # Log history
                history = {
                    "history": {
                        "prompt": [HumanMessage(content=self.prompt)],
                        "name": "classifier_agent",
                        "role": Role.CLASSIFIER,
                        "tools": [],
                        "messages": AIMessage(content="Not_Humorous, Not_Sarcastic, Offensive, Motivational"),
                    }
                }
                super().add_agent_history("classifier_agent", history)
                # Default to Neutral in case of any error
                return {
                    "next_agent": END,
                    "content": "Not_Humorous, Not_Sarcastic, Offensive, Motivational"
                }

            
          