"""
Gemini LLM Judge Adapter for Agentic Evaluation Framework
Adapts the Gemini judge to work with the existing LLM judge interface
"""
import asyncio
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

# Import the Gemini judge
from .gemini_llm_judge import GeminiEvaluator, EvaluationResult

@dataclass
class GeminiJudgeResponse:
    """Response from Gemini judge adapted to framework interface"""
    judge_id: str
    score: float  # 0-1 scale (converted from 0-10)
    reasoning: str
    confidence: float
    metadata: Dict[str, Any]

class GeminiLLMJudgeAdapter:
    """Adapter to make Gemini judge compatible with existing LLM judge interface"""
    
    def __init__(self, api_key: str = None, model: str = "gemini-1.5-flash"):
        """Initialize the Gemini judge adapter"""
        self.judge_id = f"gemini-{model}"
        self.gemini_evaluator = GeminiEvaluator(api_key, model)
        self.logger = logging.getLogger(f"GeminiLLMJudgeAdapter_{model}")
        
    async def evaluate(self, prompt: str, response: str, 
                      evaluation_criteria: str, metadata: Dict[str, Any] = None) -> GeminiJudgeResponse:
        """Evaluate a response using Gemini judge"""
        
        try:
            # Use Gemini evaluator
            gemini_result = await self.gemini_evaluator.judge.evaluate(prompt, response, metadata)
            
            # Convert Gemini result to framework format
            return GeminiJudgeResponse(
                judge_id=self.judge_id,
                score=gemini_result.overall_score / 10.0,  # Convert from 0-10 to 0-1 scale
                reasoning=gemini_result.reasoning,
                confidence=self._calculate_confidence(gemini_result),
                metadata={
                    "gemini_scores": {
                        "instruction_following": gemini_result.instruction_following,
                        "completeness": gemini_result.completeness,
                        "accuracy": gemini_result.accuracy,
                        "helpfulness": gemini_result.helpfulness,
                        "clarity": gemini_result.clarity,
                        "language_quality": gemini_result.language_quality,
                        "hallucination_check": gemini_result.hallucination_check
                    },
                    "strengths": gemini_result.strengths,
                    "weaknesses": gemini_result.weaknesses,
                    "language_issues": gemini_result.language_issues,
                    "hallucination_issues": gemini_result.hallucination_issues,
                    "factual_errors": gemini_result.factual_errors,
                    "irrelevant_content": gemini_result.irrelevant_content,
                    "raw_gemini_result": gemini_result.to_dict()
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error in Gemini judge evaluation: {e}")
            return GeminiJudgeResponse(
                judge_id=self.judge_id,
                score=0.0,
                reasoning=f"Error during evaluation: {str(e)}",
                confidence=0.0,
                metadata={"error": str(e)}
            )
    
    def _calculate_confidence(self, gemini_result: EvaluationResult) -> float:
        """Calculate confidence based on Gemini result consistency"""
        # Use hallucination check and language quality as confidence indicators
        hallucination_score = gemini_result.hallucination_check / 10.0
        language_score = gemini_result.language_quality / 10.0
        
        # Higher confidence if both hallucination and language scores are high
        confidence = (hallucination_score + language_score) / 2.0
        
        # Boost confidence if there are no major issues
        if not gemini_result.factual_errors or gemini_result.factual_errors == ["Could not verify facts"]:
            confidence += 0.1
        
        if not gemini_result.hallucination_issues or gemini_result.hallucination_issues == ["Could not assess hallucinations"]:
            confidence += 0.1
            
        return min(1.0, confidence)

class GeminiJudgeEnsemble:
    """Ensemble wrapper for Gemini judge (single judge for now)"""
    
    def __init__(self, gemini_judge: GeminiLLMJudgeAdapter):
        self.gemini_judge = gemini_judge
        self.logger = logging.getLogger("GeminiJudgeEnsemble")
    
    async def evaluate_consensus(self, prompt: str, response: str, 
                               evaluation_criteria: str, 
                               metadata: Dict[str, Any] = None) -> 'GeminiConsensusResult':
        """Evaluate using Gemini judge (single judge consensus)"""
        
        try:
            # Get Gemini evaluation
            gemini_response = await self.gemini_judge.evaluate(prompt, response, evaluation_criteria, metadata)
            
            # Create consensus result (single judge = 100% consensus)
            return GeminiConsensusResult(
                final_score=gemini_response.score,
                judge_responses=[gemini_response],
                consensus_confidence=gemini_response.confidence,
                disagreement_level=0.0,  # No disagreement with single judge
                reasoning=gemini_response.reasoning,
                gemini_analysis={
                    "instruction_following": gemini_response.metadata["gemini_scores"]["instruction_following"],
                    "completeness": gemini_response.metadata["gemini_scores"]["completeness"],
                    "accuracy": gemini_response.metadata["gemini_scores"]["accuracy"],
                    "helpfulness": gemini_response.metadata["gemini_scores"]["helpfulness"],
                    "clarity": gemini_response.metadata["gemini_scores"]["clarity"],
                    "language_quality": gemini_response.metadata["gemini_scores"]["language_quality"],
                    "hallucination_check": gemini_response.metadata["gemini_scores"]["hallucination_check"]
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error in Gemini consensus evaluation: {e}")
            # Return error result
            error_response = GeminiJudgeResponse(
                judge_id=self.gemini_judge.judge_id,
                score=0.0,
                reasoning=f"Evaluation failed: {str(e)}",
                confidence=0.0,
                metadata={"error": str(e)}
            )
            
            return GeminiConsensusResult(
                final_score=0.0,
                judge_responses=[error_response],
                consensus_confidence=0.0,
                disagreement_level=0.0,
                reasoning=f"Evaluation failed: {str(e)}",
                gemini_analysis={}
            )

@dataclass
class GeminiConsensusResult:
    """Consensus result from Gemini judge"""
    final_score: float
    judge_responses: List[GeminiJudgeResponse]
    consensus_confidence: float
    disagreement_level: float
    reasoning: str
    gemini_analysis: Dict[str, float]  # Detailed Gemini scores

# Factory function for easy setup
def create_gemini_judge(api_key: str = None, model: str = "gemini-1.5-flash") -> GeminiLLMJudgeAdapter:
    """Create a Gemini judge adapter"""
    return GeminiLLMJudgeAdapter(api_key, model)

def create_gemini_judge_ensemble(api_key: str = None, model: str = "gemini-1.5-flash") -> GeminiJudgeEnsemble:
    """Create a Gemini judge ensemble"""
    gemini_judge = create_gemini_judge(api_key, model)
    return GeminiJudgeEnsemble(gemini_judge)
