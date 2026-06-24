from typing import Annotated, Any, TypedDict
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.prebuilt import create_react_agent, InjectedState
from langgraph.graph import StateGraph, START, MessagesState, END
from langgraph.types import Command
from langchain_core.runnables import RunnableConfig
from agents.base_agent import BaseAgent, CustomState
from agents.ver_generator import VerGeneratorAgent
#from agents.hitl import HumanInTheLoopAgent
from agents.judge import JudgeAgent
from agents.hitl import HumanInTheLoopAgent
from agents.multimedia_feature_extractor import MultiMediaFeatureExtractorAgent
from agents.classifier import ClassifierAgent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from schemas.prompts import SUPERVISOR_PROMPT
from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable
from typing import Optional, Dict
from langgraph.graph import MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.types import interrupt
from schemas.role import Role
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline
from transformers import BitsAndBytesConfig
import torch
from langgraph.prebuilt.interrupt import (
    ActionRequest,
    HumanInterrupt,
    HumanInterruptConfig,
    HumanResponse,
)


device = "cpu"
class SupervisorAgent(BaseAgent):
    def __init__(self, config: Optional[RunnableConfig] = None, state: Optional[CustomState] = None):
         # Initialize with a dummy runnable if none provided
        
        self.state = state or {
            "messages": {},
            "review_text": "",
            "review_images": None,
            "review_id": "1",
            "agents": {
                "supervisor": {
                    "history": {
                        "prompt": [
                        SystemMessage(content=SUPERVISOR_PROMPT),
                    ],
                        "name": "supervisor",
                        "role": Role.SUPERVISOR,
                        "tools": [],
                        "messages": []
                    },
                },
            },
            
        }
        
        self.config = config # Identity function as default runnable
       
        self.graph = None
        self.chat_model = None
        self.vlm_model = None      
        self.vlm_tokenizer = None
        self.vlm_processor = None
  

    def __call__(self, agent_name: str, state: CustomState, config: RunnableConfig, is_react_agent: bool = True, model=None, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type="sentiment"):
        #if not bool(self.state["review_text"]) or not bool(self.state["review_images"]):
        #    raise ValueError("Review text and image must be provided")

    

        self.chat_model = ChatHuggingFace(llm=model)
        self.prompt = SUPERVISOR_PROMPT
        self.tools = []
        self.runnable = super().__call__(agent_name, state, config, is_react_agent=True, model=self.chat_model, vlm_tokenizer=None, vlm_processor=None, vlm_model=None)
        self.vlm_tokenizer = vlm_tokenizer
        self.vlm_processor = vlm_processor
        self.vlm_model = vlm_model

        #if not self.graph:
        return self.compile_agent(state, classification_type)
        

    def compile_agent(self, state: CustomState, classification_type="sentiment"):
        if not hasattr(self, 'runnable') or self.runnable is None:
            raise ValueError("Runnable not initialized. Call __call__ first.")
        torch.cuda.empty_cache()
        # Initialize the checkpointer with the config
        checkpointer = InMemorySaver()
     
        # Initialize all agents first
        multimedia_feature_extractor_agent = self.agent_node(MultiMediaFeatureExtractorAgent, "multimedia_feature_extractor_agent", is_react_agent=False, model=None, vlm_tokenizer=self.vlm_tokenizer, vlm_processor=self.vlm_processor, vlm_model=self.vlm_model)
        ver_generator = self.agent_node(VerGeneratorAgent, "ver_generator_agent", is_react_agent=False, model=None, vlm_tokenizer=self.vlm_tokenizer, vlm_processor=self.vlm_processor, vlm_model=self.vlm_model, classification_type=classification_type)
        judge_agent = self.agent_node(JudgeAgent, "judge_agent", is_react_agent=True, model=self.chat_model, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type=classification_type)
        #hitl_agent = self.agent_node(HumanInTheLoopAgent, "hitl_agent", is_react_agent=False, model=None)
        hitl_subgraph = HumanInTheLoopAgent().get_graph()
        classifier_agent = self.agent_node(ClassifierAgent, "classifier_agent", is_react_agent=True, model=self.chat_model, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type=classification_type)
        
        # Now build the graph with the initialized agents
        emotion_detector_graph = (
            # Build the graph with input and output schemas specified
            StateGraph(CustomState) 
            .add_node("supervisor", self.runnable)
            .set_entry_point("supervisor")
            .add_node("multimedia_feature_extractor_agent", multimedia_feature_extractor_agent)
            .add_node("ver_generator_agent", ver_generator)
            .add_node("judge_agent", judge_agent)
            .add_node("hitl_agent", hitl_subgraph)
            .add_node("classifier_agent", classifier_agent)
            .add_edge(START, "supervisor")
            .add_edge("supervisor", "multimedia_feature_extractor_agent")
            .add_edge("multimedia_feature_extractor_agent", "ver_generator_agent")
            .add_edge("ver_generator_agent", "judge_agent")
            .add_edge("judge_agent", "hitl_agent")
            .add_conditional_edges(
                "hitl_agent",
                self.should_retry,
                {
                    "ver_generator_agent": "ver_generator_agent",
                    "classifier_agent": "classifier_agent"
                },

            )
            .add_edge("classifier_agent", END)
            .compile(checkpointer=checkpointer)
        )

        history = {
                "history": {
                    "prompt": [
                        HumanMessage(content=self.prompt),
                    ],
                    "name": "supervisor",
                    "role": Role.SUPERVISOR,
                    "tools": [],
                    "messages": AIMessage(content=self.prompt.split("Assistant: ")[1].strip()),
                }   
            }
            
            # Then update the agent history
        self.state = super().add_agent_history("supervisor", history)
        
        #print(complaint_detector_graph.invoke(input=input_data, config=self.config))
        return emotion_detector_graph



    def agent_node(self, agentModel: BaseAgent, agent_name: str, is_react_agent: bool = True, model=None, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type="sentiment"):
        print(f"\n{'='*50}")
        print(f"Creating agent node for: {agent_name}")
        print(f"Agent Model: {agentModel.__name__}")
        print(f"VLM Model provided: {vlm_model is not None}")
        print(f"Self VLM Model: {hasattr(self, 'vlm_model') and self.vlm_model is not None}")
        print(f"Is React Agent: {is_react_agent}")
        
        def _agent_node(state: CustomState, config: Optional[RunnableConfig] = None) -> Any:
            print(f"\n{'='*50}")
            print(f"Executing agent: {agent_name}")
            
            try:
                # Create a new agent instance with the current state
                agent = agentModel(config or self.config, state)
                
                # Determine which VLM components to use
                use_vlm_tokenizer = vlm_tokenizer if vlm_tokenizer is not None else getattr(self, 'vlm_tokenizer', None)
                use_vlm_processor = vlm_processor if vlm_processor is not None else getattr(self, 'vlm_processor', None)
                use_vlm_model = vlm_model if vlm_model is not None else getattr(self, 'vlm_model', None)
                
                print(f"Using VLM model: {use_vlm_model is not None}")
                
                # Call the agent and get the result and updated state
                result = agent(
                    agent_name, 
                    state, 
                    config or self.config, 
                    is_react_agent, 
                    model, 
                    use_vlm_tokenizer,
                    use_vlm_processor,
                    use_vlm_model,
                    classification_type
                )
                
                # Get the updated state from the agent
                updated_state = getattr(agent, 'state', state)
                
                # Debug print the result type
                print(f"Agent {agent_name} returned result of type: {type(result).__name__}")
                
                # If the result is a Command, convert it to a proper response
                if hasattr(result, 'goto') and hasattr(result, 'update'):
                    print(f"Command result - Next agent: {result.goto}")
                    return {
                        **updated_state,
                        "next_agent": result.goto,
                        "messages": [result.update.get("messages", [])]
                    }
                
                # Return the result along with the updated state
                if isinstance(result, dict):
                    print(f"Dict result with keys: {list(result.keys())}")
                    return {**updated_state, **result}
                    
                print(f"Returning message result")
                return {"messages": result} if isinstance(result, (str, list)) else {"messages": [str(result)]}
                
            except Exception as e:
                error_msg = f"Error in agent '{agent_name}': {str(e)}"
                print(f"\n{'!'*20} ERROR {'!'*20}")
                print(error_msg)
                import traceback
                traceback.print_exc()
                print(f"{'!'*50}\n")
                
                return {
                    **state,
                    "messages": [AIMessage(content=error_msg)],
                    "error": str(e)
                }
        
        return _agent_node


    def should_retry(self, state: CustomState) -> str:
        """Determine the next node based on HumanResponse"""
        print("HUMMMMMMMMMMMMMMMMMMMMAAAAAAAAAAAAAAAANNNNNNNNN", state["iterator"])
        human_response = state.get("HumanResponse")
        if human_response is None:
            return "ver_generator_agent"
        if human_response.content.strip() != "Accepted":
            print("HUMMMMMMMMMMMMMMMMMMMMAAAAAAAAAAAAAAAANNNNNNNNN")
            return "ver_generator_agent"
        else:
            print("ANIMAAAAAAAAAAAAAAAAAAAAAAAAAALLLLLLLLLLLLLLLL")
            return "classifier_agent"

      