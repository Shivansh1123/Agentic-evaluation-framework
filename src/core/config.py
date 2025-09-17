"""
Configuration management for the Agentic Evaluation Framework
"""
import yaml
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

@dataclass
class EvaluationConfig:
    """Configuration for evaluation parameters"""
    
    # Dimension weights (must sum to 1.0)
    dimension_weights: Dict[str, float]
    
    # Processing configuration
    batch_size: int = 32
    max_workers: int = 4
    timeout_seconds: int = 300
    
    # Scoring thresholds
    hallucination_threshold: float = 0.3
    coherence_threshold: float = 0.5
    instruction_threshold: float = 0.7
    
    # Model configurations
    embedding_model: str = "all-MiniLM-L6-v2"
    llm_judge_model: str = "gpt-3.5-turbo"
    
    # Feature toggles
    enable_verbalizer_testing: bool = True
    enable_entropy_analysis: bool = True
    enable_knowledge_validation: bool = True
    
    def __post_init__(self):
        """Validate configuration after initialization"""
        # Check dimension weights sum to 1.0
        weight_sum = sum(self.dimension_weights.values())
        if abs(weight_sum - 1.0) > 0.001:
            raise ValueError(f"Dimension weights must sum to 1.0, got {weight_sum}")
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EvaluationConfig':
        return cls(**data)

# Default configuration
DEFAULT_CONFIG = EvaluationConfig(
    dimension_weights={
        "instruction_following": 0.3,
        "hallucination_detection": 0.3,
        "assumption_control": 0.2,
        "coherence_accuracy": 0.2
    }
)
