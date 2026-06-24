from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.messages import AnyMessage, BaseMessage
from typing import TypedDict, Dict, List, Any, Optional, Annotated
from langgraph.graph import add_messages
from langgraph.types import Command
from langgraph.graph import START
from abc import ABC, abstractmethod
from schemas.role import Role
from langgraph.prebuilt import create_react_agent
from langgraph.graph.message import add_messages
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.graph.message import add_messages


class AgentHistory(TypedDict):
    prompt: Any
    name: str
    role: Role
    tools: list[Any]
    messages: list[AnyMessage] | AnyMessage
    updated_prompt: list[AnyMessage] | AnyMessage
    updated_message: list[AnyMessage] | AnyMessage
    last_updated_message: list[AnyMessage] | AnyMessage
    second_last_updated_message: list[AnyMessage] | AnyMessage
    final_updated_message: list[AnyMessage] | AnyMessage

class AgentData(TypedDict):
    history: AgentHistory

class CustomState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # Changed from Annotated[list, AnyMessage] to Dict[str, Any]
    review_text: str
    review_images: Optional[str]
    review_videos: Optional[str]
    review_id: str
    multimedia_description: str
    agents: Dict[str, AgentData]
    HumanResponse: Dict[str, AnyMessage] | AnyMessage
    classifierResponse: Dict[str, AnyMessage] | AnyMessage
    _next: Any
    iterator: Annotated[int, lambda old, new: new if new is not None else old]
    last_score: Annotated[float, lambda old, new: new if new is not None else old]
    current_score: Annotated[float, lambda old, new: new if new is not None else old]
    second_last_score: Annotated[float, lambda old, new: new if new is not None else old]

class BaseAgent(ABC):
    def __init__(self, config: RunnableConfig, state: Optional[CustomState] = None):
        self.config = config or {
            "configurable": {
                "thread_id": "1"
            }
        }
        self.state = state or {
            "messages": {},
            "review_text": "",
            "review_images": "",
            "review_id": "",
            "multimedia_description": "",
            "agents": {},
            "HumanResponse": {},
            "complaintDetectorResponse": {}
        }


    def __call__(self, agent_name: str, state: CustomState, config: RunnableConfig, is_react_agent: bool = True, model=None, vlm_tokenizer=None, vlm_processor=None, vlm_model=None, classification_type=None):

        # If the LLM happens to return an empty response, we will re-prompt it
        # for an actual response.
        self.state = state
        self.config = config
     
        if is_react_agent:       
            runnable = self.build_agent(agent_name, self.state, is_react_agent, model)
            return runnable
            #return self.invoke_agent(self.state, config)
        else:
            runnable = self.build_agent(agent_name, self.state, is_react_agent, model)
            self.compile_agent()
            return runnable
            #return self.invoke_agent(self.state, config)



    def build_agent(self, agent_name: str, state: CustomState, is_react_agent: bool = True, model=None):       
        if is_react_agent:            
            tools = getattr(self, 'tools', [])
            prompt = getattr(self, 'prompt', [])

            checkpointer = getattr(self, 'checkpointer', None)
            self.runnable = create_react_agent(
                model=model,
                tools=tools,
                prompt=prompt,
                name=agent_name,
                checkpointer=checkpointer
            )
    
        
        return self.runnable


    @abstractmethod
    def compile_agent(self, **kwargs):
        pass

    
    
    def invoke_agent(self, config: RunnableConfig):
        max_iterations = 3
        recursion_limit = 2 * max_iterations + 1    
        agent_with_recursion_limit = self.runnable.with_config(recursion_limit=recursion_limit)
        result = agent_with_recursion_limit.invoke({
            "messages": [{"role": "user", "content": "Rewrite this review {review_text} and {review_image}"}]
        })
    
        #define the output structure and functions
        '''if not result.tool_calls and ( # fix result structure
            not result.content
            or isinstance(result.content, list)
            and not result.content[0].get("text")
        ):
            messages = self.state["messages"]["prompt"] + [("user", "Respond with a real output.")]
            self.state = {**self.state, "messages": messages}'''
       
        return result




    def add_agent_history(self, agent_name: str, history: dict):
        """
        Adds or updates the history for the specified agent in state['agents'][agent_name].
        
        Args:
            agent_name (str): The key for the agent in state['agents'].
            history (dict): The history dictionary containing the agent's conversation history.
        """
        # Ensure the agents dictionary exists
        if "agents" not in self.state:
            self.state["agents"] = {}
            
        # If the agent doesn't exist, create it with the provided history
        if agent_name not in self.state["agents"]:
            self.state["agents"][agent_name] = history
        else:
            # If the agent exists, update its history
            if "history" not in self.state["agents"][agent_name]:
                self.state["agents"][agent_name]["history"] = {}
                
            # Update the history with the new values
            for key, value in history.get("history", {}).items():
                self.state["agents"][agent_name]["history"][key] = value
        return self.state

    def update_multimedia_description(self, multimedia_description: str):
        if "multimedia_description" not in self.state:
            self.state["multimedia_description"] = ""
        self.state["multimedia_description"] = multimedia_description
        return self.state

    def prepare_inputs_for_vllm(self, messages, processor):
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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

        return {
            'prompt': text,
            'multi_modal_data': mm_data,
            'mm_processor_kwargs': video_kwargs
        }
