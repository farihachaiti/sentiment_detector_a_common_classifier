from enum import Enum, auto

class Role(Enum):
    """
    Defines the possible roles in the conversation.
    """
    user = auto()
    system = auto()
    assistant = auto()
    SUPERVISOR = auto()
    VER_GENERATOR = auto()
    HumanInTheLoop = auto()
    Judge= auto()
    IMAGE_EXTRACTOR = auto()
    MULTIMEDIA_FEATURE_EXTRACTOR = auto()
    EMOTION_DETECTOR = auto()
    COMPLAINT_DETECTOR = auto()
    CLASSIFIER = auto()
    
