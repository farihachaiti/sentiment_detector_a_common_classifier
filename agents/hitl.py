from typing import Annotated, Callable
from langchain_core.tools import BaseTool, tool as create_tool
from PIL import Image
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.prebuilt import create_react_agent, InjectedState
from langgraph.graph import StateGraph, START, MessagesState, END
from langgraph.types import Command
from langgraph.types import interrupt
from langchain_core.runnables import RunnableConfig
from agents.base_agent import BaseAgent, CustomState
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from schemas.prompts import SUPERVISOR_PROMPT, VER_GENERATOR_PROMPT, JUDGE_PROMPT, HITL_PROMPT, HITL_PROMPT2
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
import re



class HumanInTheLoopAgent(BaseAgent):
    def __init__(self, config: Optional[RunnableConfig] = None, state: Optional[CustomState] = None):
        #super().__init__(config, state)
        self.prompt = None
        self.tools = []
        self.generated_ver = None
        self.final_prob = None
        self.updated_prompt = None
        self.state = state
        self.config = config
        self.runnable = self._build_graph(self.state, self.config)
        self.classification_type = None


    def __call__(self, agent_name: str, state: CustomState, config: RunnableConfig, is_react_agent: bool = True, model=None, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type=None):
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")
        
        self.prompt = None
   
        
        #self.runnable = super().__call__(agent_name, state, config, is_react_agent=True, model=llm)
        
        
        self.generated_ver = self.state["agents"]["ver_generator_agent"]['history']['messages'].content if hasattr(self.state["agents"]["ver_generator_agent"]['history']['messages'], 'content') else str(self.state["agents"]["ver_generator_agent"]['history']['messages'])
            
        # Return the message in the expected format
        return {
            "messages": [AIMessage(content=f"Please review the generated Judge Agent's review: {self.state['messages'][-1].content}")],
        }

    def _build_graph(self, state: CustomState, config: RunnableConfig):
        self.state = state
        self.config = config
        self.runnable_builder = StateGraph(CustomState)
        self.runnable_builder.add_node('interrupt', self.interrupt_node)
        self.runnable_builder.set_entry_point("interrupt")
        self.runnable_builder.add_edge(START, 'interrupt')
        self.runnable_builder.add_edge('interrupt', END)

        return self.runnable_builder.compile()

    def get_graph(self, classification_type=None):
        self.classification_type = classification_type
        return self.runnable

    def compile_agent(self, state: CustomState):
        print('QUEEEEEEEEEEEEEEEN', state["iterator"])
        self.state = state
        if self.classification_type=='complaint':
            self.prompt = HITL_PROMPT.format(review_text=self.state['review_text'], multimedia_description= self.state["multimedia_description"], generated_ver = self.generated_ver)
        else:
            self.prompt = HITL_PROMPT2.format(review_text=self.state['review_text'], multimedia_description= self.state["multimedia_description"], generated_ver = self.generated_ver)
        print('JACKKKKKKKKKKKKKKKKKKKKKKK', self.state["iterator"])
        print('JACKKKKKKKKKKKKKKKKKKKKKKK', self.state["current_score"])
        print('JACKKKKKKKKKKKKKKKKKKKKKKK', self.state["last_score"])
        print('JACKKKKKKKKKKKKKKKKKKKKKKK', self.state["second_last_score"])
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")
        if "hitl_agent" in self.state["agents"] and "history" in self.state["agents"]["hitl_agent"]:
            print("KIIIIIIIINGGGGGGG6")
            if self.state["iterator"] >= 2:
                print("KIIIIIIIINGGGGGGG7")
                self.state["second_last_score"] = self.state["last_score"]
                self.state["last_score"] = self.state["current_score"]
                
                if self.state["current_score"] == self.state["last_score"] == self.state["second_last_score"]:
                    print("KIIIIIIIINGGGGGGG1")
                    if "final_updated_message" in self.state["agents"]["ver_generator_agent"]["history"]:
                        self.state["agents"]["ver_generator_agent"]["history"]["messages"] = self.state["agents"]["ver_generator_agent"]["history"]["final_updated_message"]
                    else:
                        pass
                elif self.state["current_score"] == self.state["last_score"] and self.state["current_score"] != self.state["second_last_score"]:
                    print("KIIIIIIIINGGGGGGG2")
                    if "final_updated_message" in self.state["agents"]["ver_generator_agent"]["history"]:
                        self.state["agents"]["ver_generator_agent"]["history"]["messages"] = self.state["agents"]["ver_generator_agent"]["history"]["final_updated_message"]
                    else:
                        pass
                elif self.state["current_score"] == self.state["second_last_score"] and self.state["current_score"] != self.state["last_score"]:
                    print("KIIIIIIIINGGGGGGG3")
                    if "final_updated_message" in self.state["agents"]["ver_generator_agent"]["history"]:
                        self.state["agents"]["ver_generator_agent"]["history"]["messages"] = self.state["agents"]["ver_generator_agent"]["history"]["final_updated_message"]
                    else:
                        pass
                else:
                    best_score = max(self.state["current_score"], self.state["last_score"], self.state["second_last_score"])
                    print(best_score)
                    if best_score == self.state["last_score"]:
                        print("KIIIIIIIINGGGGGGG2")
                        if "last_updated_message" in self.state["agents"]["ver_generator_agent"]["history"]:
                            self.state["agents"]["ver_generator_agent"]["history"]["messages"] = self.state["agents"]["ver_generator_agent"]["history"]["last_updated_message"]
                        else:
                            pass
                    elif best_score == self.state["second_last_score"]:
                        print("KIIIIIIIINGGGGGGG3")
                        if "second_last_updated_message" in self.state["agents"]["ver_generator_agent"]["history"]:
                            self.state["agents"]["ver_generator_agent"]["history"]["messages"] = self.state["agents"]["ver_generator_agent"]["history"]["second_last_updated_message"]  
                        else:
                            pass
                    else:
                        print("KIIIIIIIINGGGGGGG4")
                        if "final_updated_message" in self.state["agents"]["ver_generator_agent"]["history"]:
                            self.state["agents"]["ver_generator_agent"]["history"]["messages"] = self.state["agents"]["ver_generator_agent"]["history"]["final_updated_message"]                      
                        else:
                            pass
            elif self.state["iterator"] == 1:
                if self.state["current_score"] == self.state["last_score"] or self.state["current_score"] < self.state["last_score"]:
                    print("KIIIIIIIINGGGGGGG4")
                    if "last_updated_message" in self.state["agents"]["ver_generator_agent"]["history"]:
                        print('MESSGES VER',self.state["agents"]["ver_generator_agent"]["history"])
                        self.state["agents"]["ver_generator_agent"]["history"]["messages"] = self.state["agents"]["ver_generator_agent"]["history"]["last_updated_message"]
                    else:
                        print('MESSGES VER2',self.state["agents"]["ver_generator_agent"]["history"])
                        pass
            else:
                print("KIIIIIIIINGGGGGGG5")
                
            
            self.state["agents"]["hitl_agent"]["history"]["updated_message"] = HumanMessage(content=self.updated_prompt)
            self.state["HumanResponse"] = HumanMessage(content=self.updated_prompt)
        else:
            history = {
                "history": {
                    "prompt": [
                        SystemMessage(content=self.prompt),
                    ],
                    "name": "hitl_agent",
                    "role": Role.HumanInTheLoop,
                    "tools": [],
                    "messages": HumanMessage(content=self.updated_prompt),
                }   
            }

            # Add to agent history
            super().add_agent_history("hitl_agent", history)
            print("KIIIIIIIINGGGGGGG8")
            self.state["second_last_score"] = self.state["last_score"]
            self.state["last_score"] = self.state["current_score"]
            self.state["HumanResponse"] = HumanMessage(content=self.updated_prompt)
        
        print('JACKKKKKKKKKKKKKKKKKKKKKKK', self.state["iterator"])
        print('JACKKKKKKKKKKKKKKKKKKKKKKK', self.state["current_score"])
        print('JACKKKKKKKKKKKKKKKKKKKKKKK', self.state["last_score"])
        print('JACKKKKKKKKKKKKKKKKKKKKKKK', self.state["second_last_score"])
        return self.state



    def get_final_probability(self, initpart):
        json_part = re.sub(r'\b0+(\d+\.\d+)\b', r'\1', initpart)
        json_part = json_part.encode("ascii", "ignore").decode()
        print("thai1",json_part)
        scores = json.loads(json_part)
        print("thai2",scores)
        sentiment = float(scores["sentiment"])
        context = float(scores["context"])
        entailment = float(scores["entailment"])
        clarity = float(scores["clarity"])
        informativeness = float(scores["informativeness"])

        weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

        scores = np.array([sentiment, context, entailment, clarity, informativeness])
        print("thai3",scores)
        self.final_prob = np.dot(weights, scores)
        
        
    def interrupt_node(self, state: CustomState):
        print('hiiiiiiiiiiiiiiiiii')
        max_retries = 2
        print("THAIIIIIIII1")
        while state['iterator'] <= max_retries: 
            print("THAIIIIIIII2")
            state = interrupt(self.prompt)
            print("THAIIIIIIII3")
            print("THAIIIIIIII", state["iterator"])
            # Extract the first JSON object from the message content
            
            content = state['messages'][-1].content
            
            # Try to find and extract JSON part with more flexible matching
            json_part = None
            
            # Try to find complete JSON object first
            json_match = re.search(r'\{(?:[^{}"\']|"(?:\\[\s\S]|[^"])*"|\'(?:\\[\s\S]|[^\'])*\'|\{[^{}]*\})*\}', content, re.DOTALL)
            
            if not json_match:
                # Fallback: try to find JSON-like content between triple backticks
                json_match = re.search(r'```(?:json)?\s*({[\s\S]*?})\s*```', content)
          
                if json_match:
                    json_part = json_match.group(1)
                else:
                    json_part = content
         
            else:
                json_part = json_match.group(0)
            
            json_part = re.sub(r'\b0+(\d+\.\d+)\b', r'\1', json_part)  # Remove leading zeros
        
            json_part = json_part.encode("ascii", "ignore").decode()  # Remove non-ASCII
       
            print("Extracted JSON:", json_part)
            
            def clean_json_string(json_str):
                # This pattern matches:
                # 1. A number followed by non-JSON characters (with or without spaces)
                # 2. Handles both integer and decimal numbers
                pattern = r'(\d+\.?\d*)(\s*[^,}\]]+)?'
                # Replace any non-JSON content after numbers with just the number
                cleaned = re.sub(pattern, r'\1', json_str)
                return cleaned
                
            def clean_scores(data):
                cleaned = {}
                for key, value in data.items():
                    if isinstance(value, (int, float)):
                        cleaned[key] = float(value)
                    elif isinstance(value, str):
                        # Try to extract a number from the string
                        num_match = re.search(r'\d+(\.\d+)?', value)
                        if num_match:
                            cleaned[key] = float(num_match.group(0))
                return cleaned
            
            # Try to parse the JSON
            try:
                # First try to parse as is             
                scores = json.loads(json_part)               
            except json.JSONDecodeError:
                try:
                    # If that fails, clean the JSON string and try again
                    cleaned_json = clean_json_string(json_part)
                    scores = json.loads(cleaned_json)
                    print("byeeeeeeeeeeeeeeeeee5", repr(json_part))
                except json.JSONDecodeError as e:   
                    '''commas_after_floats = len(re.findall(r'\d+\.\d+', json_part)) 
                    print("byeeeeeeeeeeeeeeeeee6", commas_after_floats)                
                    if commas_after_floats == 4:
                        print("byeeeeeeeeeeeeeeeeee7", repr(json_part))
                        score_values = json_part.split(",")
                        # Set default values if parsing still fails
                        scores = {
                            "sentiment": float(score_values[0].split(":")[1].strip()) if len(score_values) > 0 and ":" in score_values[0] else (float(score_values[0]) if len(score_values) > 0 else 0.0),
                            "context": float(score_values[1].split(":")[1].strip()) if len(score_values) > 1 and ":" in score_values[1] else (float(score_values[1]) if len(score_values) > 1 else 0.0),
                            "entailment": float(score_values[2].split(":")[1].strip()) if len(score_values) > 2 and ":" in score_values[2] else (float(score_values[2]) if len(score_values) > 2 else 0.0),
                            "clarity": float(score_values[3].split(":")[1].strip()) if len(score_values) > 3 and ":" in score_values[3] else (float(score_values[3]) if len(score_values) > 3 else 0.0),
                            "informativeness": float(score_values[4].split(":")[1].strip()) if len(score_values) > 4 and ":" in score_values[4] else (float(score_values[4]) if len(score_values) > 4 else 0.0),
                        }
                    elif commas_after_floats > 4:
                        print("byeeeeeeeeeeeeeeeeee8", repr(json_part))
                        scores = {}
                        keys = ["sentiment", "context", "entailment", "clarity", "informativeness"]
                        score_values = re.split(r'"([^"]+)"\s*:\s*([0-9]*\.?[0-9]+)', json_part)
                        print("byeeeeeeeeeeeeeeeeee9", score_values)
                        for i, key in enumerate(keys):
                            if i < len(score_values) and ":" in score_values[i]:
                                scores[key] = float(score_values[i].split(":")[1].strip())
                        print("byeeeeeeeeeeeeeeeeee10", score_values)
                    else:'''
                    print("byeeeeeeeeeeeeeeeeee9", json_part)
                    scores = {
                        "sentiment": 0.0,
                        "context": 0.0,
                        "entailment": 0.0,
                        "clarity": 0.0,
                        "informativeness": 0.0
                    }
            print(scores) 
            # Clean the scores
            cleaned_scores = clean_scores(scores)
            print("Cleaned scores:", cleaned_scores)
            
            # Get values with defaults if keys are missing
            values = list(cleaned_scores.values())

            sentiment = values[0] if len(values) > 0 else 0.0
            context = values[1] if len(values) > 1 else 0.0
            entailment = values[2] if len(values) > 2 else 0.0
            clarity = values[3] if len(values) > 3 else 0.0
            informativeness = values[4] if len(values) > 4 else 0.0

            weights = np.array([0.3, 0.175, 0.175, 0.175, 0.175])
            
            scores = np.array([sentiment, context, entailment, clarity, informativeness])
            print("thai3",scores)
            self.final_prob = float(np.dot(weights, scores))
            state["current_score"] = self.final_prob
            print('hiiiiiiiiiiiiiiiiiii', self.final_prob, sentiment, context, entailment, clarity, informativeness)
            prob = None
            sent = None
            if self.classification_type == "complaint":
                prob = 0.6
                sent = 0.6
                lower_cat = 0.7
            else:
                prob = 0.1
                sent = 0.1
                lower_cat = 0.1
            if (self.final_prob >= prob or sentiment >= sent) or state['iterator'] >= max_retries:
                print("ACCEPTEDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD")
    
                self.updated_prompt = "Accepted"
                state = self.compile_agent(state)
                if state['iterator'] > max_retries:
                    break

                state['iterator'] += 1
                return {
                       "agents": {
                        **state.get("agents", {}),
                        "hitl_agent": state["agents"]["hitl_agent"],
                    },
                    "iterator": state["iterator"],
                    "last_score": state["last_score"],
                    "current_score": state["current_score"],
                    "second_last_score": state["second_last_score"],
                    "HumanResponse": HumanMessage(content="Accepted"),
                    "messages": [HumanMessage(content="Accepted")],
                }
            else:
                score_names = ['sentiment', 'context', 'entailment', 'clarity', 'informativeness']

                # Get scores lower than 0.8 with their names
                low_scores = {name: score for name, score in zip(score_names, scores) if score <lower_cat}

                
                print("Scores below {lower_cat}:", low_scores)
                
                
                # Find all categories with the minimum score
                lowest_categories = [name for name, score in low_scores.items() if score < lower_cat]
                messages = []
           
                if 'sentiment' in lowest_categories:
                    messages.append("- Maintain the same sentiment as the original text")
                if 'context' in lowest_categories:
                    messages.append("- Maintain the same context as the original text")
                if 'entailment' in lowest_categories:
                    messages.append("- Focus on better alignment with the original text and the multimedia description")
                if 'clarity' in lowest_categories:
                    messages.append("- Be more clear and mention every aspect from the original text and the multimedia description")
                if 'informativeness' in lowest_categories:
                    messages.append("- Elaborate more on the information from the original text and the multimedia description")
                
                msg = "Important: Please improve the following aspects in your new text:\n"
                msg += "\n".join(messages)
                self.updated_prompt = msg
                state = self.compile_agent(state)
                print("REJECTEDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD", state['iterator'])
                if state['iterator'] > max_retries:
                    break
                state['iterator'] += 1
                return {
                    "agents": {
                        **state.get("agents", {}),
                        "hitl_agent": state["agents"]["hitl_agent"],
                    },
                    "iterator": state["iterator"],
                    "last_score": state["last_score"],
                    "current_score": state["current_score"],
                    "second_last_score": state["second_last_score"],
                    "HumanResponse": HumanMessage(content=msg),
                    "messages": [HumanMessage(content=msg)],
                }
 
        return {
            "agents": {
                    **state.get("agents", {}),
                    "hitl_agent": state["agents"]["hitl_agent"],
            },
            "iterator": state["iterator"],
            "last_score": state["last_score"],
            "current_score": state["current_score"],
            "second_last_score": state["second_last_score"],
            "HumanResponse": HumanMessage(content="Accepted"),
            "messages": [HumanMessage(content="Accepted")],
            }

