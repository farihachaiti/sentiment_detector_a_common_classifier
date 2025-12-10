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
from schemas.prompts import FINAL_JUDGE_PROMPT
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

class FinalJudgeAgent(BaseAgent):
    def __init__(self, config: Optional[RunnableConfig] = None, state: Optional[CustomState] = None):
         # Initialize with a dummy runnable if none provided
        self.state = state
        if config is None:
            self.config = {
                "configurable": {
                    "thread_id": "1"
                }
            } 
        else:
            self.config = config # Identity function as default runnable
        self.prompt = None
        self.tools = None
        self.generated_ver = None


    def __call__(self, agent_name: str, state: CustomState, config: RunnableConfig, is_react_agent: bool = True, model=None, vlm_tokenizer=None, vlm_processor=None, vlm_model=None):
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")

     
        llm = model
  
        self.tools = []
        self.generated_ver = self.state["agents"]["ver_generator_agent"]['history']['messages'].content if hasattr(self.state["agents"]["ver_generator_agent"]['history']['messages'], 'content') else str(self.state["agents"]["ver_generator_agent"]['history']['messages'])
        #self.prompt = JUDGE_PROMPT.format(review_text=self.state["review_text"], image_description=self.state["image_description"], ver=self.generated_ver)
        #self.runnable = llm.bind_tools(tools)
        self.prompt = FINAL_JUDGE_PROMPT + "\n\n" + "Review: " + f"{self.state['review_id']}. " + f"{self.generated_ver}" + "\n\n" + "Complaint Detector Response: " + f"{self.state['complaintDetectorResponse']}"
        self.state["messages"] = self.state["messages"] + [HumanMessage(content=self.prompt)]
        self.runnable = super().__call__(agent_name, state, config, is_react_agent=True, model=llm, vlm_tokenizer=None, vlm_processor=None, vlm_model=None)
        print("ITERAAAAAAAAAAAAAAAAAAAAAAA", self.state["finalJudgeResponse"])
        
        response = self.compile_agent(state)
        
        # Return the response as a dictionary
        return {
            "messages": [AIMessage(content=response.get("content", "") if isinstance(response.get("content", ""), str) else str(response.get("content", "")))],
            "finalJudgeResponse": self.state["finalJudgeResponse"]
        }


    def compile_agent(self, state: CustomState):     
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")#
        torch.cuda.empty_cache()
        with torch.no_grad():
            response = self.runnable.invoke(
                {"messages": [("user", self.prompt)]},
                config=self.config
            )
        torch.cuda.empty_cache()

        if "final_judge_agent" in self.state["agents"] and "history" in self.state["agents"]["final_judge_agent"]:
            # Update existing history   
            response_content = response['messages'][1].content if hasattr(response['messages'][1], 'content') else str(response['messages'][1])
            self.state["agents"]["final_judge_agent"]["history"]["messages"] = AIMessage(content=response_content)
            # Update the prompt if it's the first time

        else:
            history = {
                "history": {
                    "prompt": [
                        SystemMessage(content=self.prompt),
                    ],
                    "name": "final_judge_agent",
                    "role": Role.Judge,
                    "tools": self.tools,
                    "messages": AIMessage(content=response['messages'][1].content if hasattr(response['messages'][1], 'content') else str(response['messages'][1])),
                }

            }
            super().add_agent_history("final_judge_agent", history)
            response_content = response['messages'][1].content if hasattr(response['messages'][1], 'content') else str(response['messages'][1])
     
           

        response_content = response['messages'][1].content if hasattr(response['messages'][1], 'content') else str(response['messages'][1])
        print("FINALJUDGEEEEEEEEEEEEEEEONLY MESSAGES", response_content)

        if "Accepted" in response_content and len(response_content)>0:
            self.state["finalJudgeResponse"] += 1
            return {
                "next_agent": END,
                "content": response_content
            }
        elif "Rejected" in response_content and len(response_content)>0:
            self.state["finalJudgeResponse"] += 1
            return {
                "next_agent": "complaint_detector_agent",
                "content": response_content
            }
        else:
            
            error_msg = "Failed to generate a valid Judge Agent response. "
            raise ValueError(error_msg)




    @tool
    def human_review_edit(self, generate_ver: str):
        """
        Tool to allow the user to edit the generated review.
        """
        if interrupt_config is None:
            interrupt_config = HumanInterruptConfig(
                allow_accept=True,
                allow_edit=True,
            )

        response: HumanResponse = interrupt(
            task=f"Please review and approve, or edit the generated review if necessary with args {{'generate_ver': {generate_ver}}}. ",
            resumable=True,
            args={"generate_ver": generate_ver},
            config=interrupt_config,
        )
        
        if response["type"] == "accept":
            return HumanMessage(
                content=json.dumps({
                    "human_feedback": "accept", 
                    "ver": response["args"]["generate_ver"]
                })
            )
        elif response["type"] == "edit":
            return HumanMessage(
                content=json.dumps({
                    "human_feedback": "edit",
                    "ver": response["args"]["generate_ver"]
                })
            )
        else:
            raise ValueError(f"Unknown response type: {response['type']}")
        return f"Successfully booked a stay at {hotel_name}."
       
    
    
    def add_human_in_the_loop(self,
        tool: Callable | BaseTool,
        *,
        interrupt_config: HumanInterruptConfig = None,
    ) -> BaseTool:
        """Wrap a tool to support human-in-the-loop review."""
        if not isinstance(tool, BaseTool):
            tool = create_tool(tool)

        if interrupt_config is None:
            interrupt_config = {
                "allow_accept": True,
                "allow_edit": True,
                "allow_respond": True,
            }

        @create_tool(  
            tool.name,
            description=tool.description,
            args_schema=tool.args_schema
        )
        def call_tool_with_interrupt(config: RunnableConfig, **tool_input):
            request: HumanInterrupt = {
                "action_request": {
                    "action": tool.name,
                    "args": tool_input
                },
                "config": interrupt_config,
                "description": "Please review the tool call"
            }
            response = interrupt([request])[0]  


            # approve the tool call
            if response["type"] == "accept":
                tool_response = tool.invoke(tool_input, config)
            # update tool call args
            elif response["type"] == "edit":
                tool_input = response["args"]["args"]
                tool_response = tool.invoke(tool_input, config)
            # respond to the LLM with user feedback
            elif response["type"] == "response":
                user_feedback = response["args"]
                tool_response = user_feedback
            else:
                raise ValueError(f"Unsupported interrupt response type: {response['type']}")

            return tool_response

        return call_tool_with_interrupt
        

def book_hotel(hotel_name: str):
    """Book a hotel"""
    response = interrupt(  


        f"Trying to call `book_hotel` with args {{'hotel_name': {hotel_name}}}. "
        "Please approve or suggest edits."
    )
    if response["type"] == "accept":
        pass
    elif response["type"] == "edit":
        hotel_name = response["args"]["hotel_name"]
    else:
        raise ValueError(f"Unknown response type: {response['type']}")
    return f"Successfully booked a stay at {hotel_name}."