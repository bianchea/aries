"""Channel transformations applied to a response dataset."""
from dataclasses import dataclass, field
from typing import Any, Mapping

from .contracts import PostProcessingStage


@dataclass(frozen=True)
class PostProcessingDeclaration:
    name: str
    operation: str
    stage: PostProcessingStage = PostProcessingStage.POST_DETECTION
    parameters: Mapping[str, Any] = field(default_factory=dict)
