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
from langgraph.types import interrupt, Command
from langchain_core.runnables import RunnableConfig
from agents.base_agent import BaseAgent, CustomState
from langchain_core.messages import HumanMessage, SystemMessage
from schemas.prompts import SUPERVISOR_PROMPT, VER_GENERATOR_PROMPT, HITL_PROMPT, JUDGE_PROMPT
from schemas.role import Role
from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable
from typing import TypedDict, Dict, List, Any, Optional, Annotated
from langchain_core.messages import ToolMessage
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import LlavaOnevisionForConditionalGeneration
import torch
from schemas.role import Role
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver


class State(TypedDict):
    some_text: str
        
def human_node(state: State):
    value = interrupt(
        {
            "edited_review": state["generated_ver"]
        }
    )
    return {
        "generated_ver": value
    }


# Build the graph
graph_builder = StateGraph(State)
graph_builder.add_node("human_node", human_node)
graph_builder.add_edge(START, "human_node")
checkpointer = InMemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)
# Pass a thread ID to the graph to run it.
config = {"configurable": {"thread_id": 2}}
# Run the graph until the interrupt is hit.
result = graph.invoke({"edited_review": self.generated_ver}, config=config)

print(result['__interrupt__'])
# > [
# >    Interrupt(
# >       value={'text_to_revise': 'original text'},
# >       resumable=True,
# >       ns=['human_node:6ce9e64f-edef-fe5d-f7dc-511fa9526960']
# >    )
# > ]
print(result["__interrupt__"])
# > [Interrupt(value={'text_to_revise': 'original text'}, id='6d7c4048049254c83195429a3659661d')]
human_feedback = input("Do you approve of the output?\n")
print(graph.invoke(Command(resume=human_feedback), config=config))