"""
Core data models for the Agentic Evaluation Framework
"""
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import json

@dataclass
class AgentResponse:
    """Data model for individual agent response"""
    agent_id: str
    prompt: str
    response: str
    metadata: Dict[str, Any]
    timestamp: Optional[datetime] = None
    
    def to_dict(self) -> Dict:
        data = asdict(self)
        if self.timestamp:
            data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'AgentResponse':
        if 'timestamp' in data and data['timestamp']:
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)

@dataclass
class EvaluationScores:
    """Data model for evaluation scores across all dimensions"""
    instruction_following: float
    hallucination_detection: float  # Lower is better (0 = no hallucinations)
    assumption_control: float
    coherence_accuracy: float
    composite_score: float
    confidence_intervals: Dict[str, Tuple[float, float]]
    
    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class EvaluationResult:
    """Complete evaluation result for an agent response"""
    agent_response: AgentResponse
    scores: EvaluationScores
    detailed_feedback: Dict[str, Any]
    processing_time: float
    evaluation_timestamp: datetime
    
    def to_dict(self) -> Dict:
        return {
            'agent_response': self.agent_response.to_dict(),
            'scores': self.scores.to_dict(),
            'detailed_feedback': self.detailed_feedback,
            'processing_time': self.processing_time,
            'evaluation_timestamp': self.evaluation_timestamp.isoformat()
        }

@dataclass
class BatchEvaluationReport:
    """Report for batch evaluation of multiple agents"""
    total_responses: int
    processing_time: float
    results: List[EvaluationResult]
    summary_statistics: Dict[str, Any]
    leaderboard: List[Dict[str, Any]]
    generated_at: datetime
    
    def to_dict(self) -> Dict:
        return {
            'total_responses': self.total_responses,
            'processing_time': self.processing_time,
            'results': [result.to_dict() for result in self.results],
            'summary_statistics': self.summary_statistics,
            'leaderboard': self.leaderboard,
            'generated_at': self.generated_at.isoformat()
        }
