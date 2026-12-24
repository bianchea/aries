from enum import Enum


class PostProcessingStage(str, Enum):
    RESPONSE_TRANSFORM = "response_transform"
    POST_DETECTION = "post_detection"
