"""
Main Evaluation Pipeline
Combines all evaluators to provide comprehensive agent evaluation
"""
import logging
import time
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

from ..core.models import AgentResponse, EvaluationScores, EvaluationResult, BatchEvaluationReport
from ..core.config import EvaluationConfig, DEFAULT_CONFIG
from ..evaluators.instruction_following import EnhancedInstructionFollowingEvaluator
from ..evaluators.hallucination_detector import EnhancedHallucinationDetector
from ..evaluators.assumption_control import AssumptionControlEvaluator
from ..evaluators.coherence_accuracy import CoherenceAccuracyEvaluator

logger = logging.getLogger(__name__)

class EvaluationPipeline:
    """Main pipeline for comprehensive agent evaluation"""
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or DEFAULT_CONFIG
        
        # Initialize all evaluators
        self.instruction_evaluator = EnhancedInstructionFollowingEvaluator()
        self.hallucination_detector = EnhancedHallucinationDetector(
            config={
                'enable_external_verification': True,
                'external_knowledge': {
                    'wikipedia_enabled': True,
                    'timeout': 10,
                    'max_concurrent': 3
                }
            }
        )
        self.assumption_evaluator = AssumptionControlEvaluator()
        self.coherence_evaluator = CoherenceAccuracyEvaluator()
        
        # Evaluation history for tracking
        self.evaluation_history = []
        
    def evaluate_single(self, agent_response: AgentResponse) -> EvaluationResult:
        """Evaluate a single agent response"""
        start_time = time.time()
        
        try:
            # Run all evaluators
            instruction_score, instruction_feedback = self.instruction_evaluator.evaluate(
                agent_response.prompt, agent_response.response, agent_response.metadata
            )
            
            hallucination_score, hallucination_feedback = self.hallucination_detector.evaluate(
                agent_response.prompt, agent_response.response, agent_response.metadata
            )
            
            assumption_score, assumption_feedback = self.assumption_evaluator.evaluate(
                agent_response.prompt, agent_response.response, agent_response.metadata
            )
            
            coherence_score, coherence_feedback = self.coherence_evaluator.evaluate(
                agent_response.prompt, agent_response.response, agent_response.metadata
            )
            
            # Calculate composite score using configured weights
            composite_score = self._calculate_composite_score(
                instruction_score, hallucination_score, assumption_score, coherence_score
            )
            
            # Calculate confidence intervals
            confidence_intervals = self._calculate_confidence_intervals(
                instruction_score, hallucination_score, assumption_score, coherence_score
            )
            
            # Create evaluation scores
            scores = EvaluationScores(
                instruction_following=instruction_score,
                hallucination_detection=1.0 - hallucination_score,  # Convert to accuracy score
                assumption_control=assumption_score,
                coherence_accuracy=coherence_score,
                composite_score=composite_score,
                confidence_intervals=confidence_intervals
            )
            
            # Combine detailed feedback
            detailed_feedback = {
                "instruction_following": instruction_feedback,
                "hallucination_detection": hallucination_feedback,
                "assumption_control": assumption_feedback,
                "coherence_accuracy": coherence_feedback,
                "evaluation_metadata": {
                    "evaluation_time": time.time() - start_time,
                    "config_used": self.config.to_dict(),
                    "evaluator_versions": self._get_evaluator_versions()
                }
            }
            
            # Create evaluation result
            result = EvaluationResult(
                agent_response=agent_response,
                scores=scores,
                detailed_feedback=detailed_feedback,
                processing_time=time.time() - start_time,
                evaluation_timestamp=datetime.now()
            )
            
            # Add to history
            self.evaluation_history.append(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Error evaluating agent response: {e}")
            return self._create_error_result(agent_response, str(e), time.time() - start_time)
    
    def evaluate_batch(self, agent_responses: List[AgentResponse], 
                      max_workers: Optional[int] = None) -> BatchEvaluationReport:
        """Evaluate multiple agent responses in batch"""
        start_time = time.time()
        
        if not agent_responses:
            return self._create_empty_batch_report()
        
        # Use configured max_workers or default
        max_workers = max_workers or self.config.max_workers
        
        results = []
        
        # Process in parallel if multiple workers, otherwise sequential
        if max_workers > 1 and len(agent_responses) > 1:
            results = self._evaluate_parallel(agent_responses, max_workers)
        else:
            results = self._evaluate_sequential(agent_responses)
        
        # Calculate summary statistics
        summary_stats = self._calculate_summary_statistics(results)
        
        # Generate leaderboard
        leaderboard = self._generate_leaderboard(results)
        
        # Create batch report
        report = BatchEvaluationReport(
            total_responses=len(agent_responses),
            processing_time=time.time() - start_time,
            results=results,
            summary_statistics=summary_stats,
            leaderboard=leaderboard,
            generated_at=datetime.now()
        )
        
        return report
    
    def _evaluate_parallel(self, agent_responses: List[AgentResponse], 
                          max_workers: int) -> List[EvaluationResult]:
        """Evaluate responses in parallel"""
        results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all evaluation tasks
            future_to_response = {
                executor.submit(self.evaluate_single, response): response 
                for response in agent_responses
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_response):
                try:
                    result = future.result(timeout=self.config.timeout_seconds)
                    results.append(result)
                except Exception as e:
                    logger.error(f"Error in parallel evaluation: {e}")
                    response = future_to_response[future]
                    error_result = self._create_error_result(response, str(e), 0.0)
                    results.append(error_result)
        
        return results
    
    def _evaluate_sequential(self, agent_responses: List[AgentResponse]) -> List[EvaluationResult]:
        """Evaluate responses sequentially"""
        results = []
        
        for response in agent_responses:
            try:
                result = self.evaluate_single(response)
                results.append(result)
            except Exception as e:
                logger.error(f"Error in sequential evaluation: {e}")
                error_result = self._create_error_result(response, str(e), 0.0)
                results.append(error_result)
        
        return results
    
    def _calculate_composite_score(self, instruction: float, hallucination: float, 
                                 assumption: float, coherence: float) -> float:
        """Calculate weighted composite score"""
        weights = self.config.dimension_weights
        
        # Convert hallucination score to accuracy score (1 - hallucination)
        hallucination_accuracy = 1.0 - hallucination
        
        composite = (
            instruction * weights['instruction_following'] +
            hallucination_accuracy * weights['hallucination_detection'] +
            assumption * weights['assumption_control'] +
            coherence * weights['coherence_accuracy']
        )
        
        return max(0.0, min(1.0, composite))
    
    def _calculate_confidence_intervals(self, instruction: float, hallucination: float,
                                      assumption: float, coherence: float) -> Dict[str, Tuple[float, float]]:
        """Calculate confidence intervals for each dimension"""
        # Simple confidence interval calculation based on score variance
        # In a real implementation, this would use statistical methods
        
        def calculate_ci(score: float, confidence_level: float = 0.95) -> Tuple[float, float]:
            margin = (1.0 - confidence_level) / 2
            lower = max(0.0, score - margin)
            upper = min(1.0, score + margin)
            return (lower, upper)
        
        return {
            "instruction_following": calculate_ci(instruction),
            "hallucination_detection": calculate_ci(1.0 - hallucination),
            "assumption_control": calculate_ci(assumption),
            "coherence_accuracy": calculate_ci(coherence)
        }
    
    def _calculate_summary_statistics(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Calculate summary statistics for batch results"""
        if not results:
            return {}
        
        # Extract scores
        instruction_scores = [r.scores.instruction_following for r in results]
        hallucination_scores = [r.scores.hallucination_detection for r in results]
        assumption_scores = [r.scores.assumption_control for r in results]
        coherence_scores = [r.scores.coherence_accuracy for r in results]
        composite_scores = [r.scores.composite_score for r in results]
        
        def calculate_stats(scores: List[float]) -> Dict[str, float]:
            if not scores:
                return {}
            return {
                "mean": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores),
                "std": self._calculate_std_dev(scores)
            }
        
        return {
            "instruction_following": calculate_stats(instruction_scores),
            "hallucination_detection": calculate_stats(hallucination_scores),
            "assumption_control": calculate_stats(assumption_scores),
            "coherence_accuracy": calculate_stats(coherence_scores),
            "composite_score": calculate_stats(composite_scores),
            "total_evaluations": len(results),
            "successful_evaluations": len([r for r in results if not r.detailed_feedback.get("error")]),
            "failed_evaluations": len([r for r in results if r.detailed_feedback.get("error")]),
            "average_processing_time": sum(r.processing_time for r in results) / len(results)
        }
    
    def _calculate_std_dev(self, scores: List[float]) -> float:
        """Calculate standard deviation"""
        if len(scores) < 2:
            return 0.0
        
        mean = sum(scores) / len(scores)
        variance = sum((x - mean) ** 2 for x in scores) / len(scores)
        return variance ** 0.5
    
    def _generate_leaderboard(self, results: List[EvaluationResult]) -> List[Dict[str, Any]]:
        """Generate leaderboard sorted by composite score"""
        # Sort by composite score (descending)
        sorted_results = sorted(results, key=lambda r: r.scores.composite_score, reverse=True)
        
        leaderboard = []
        for i, result in enumerate(sorted_results):
            leaderboard.append({
                "rank": i + 1,
                "agent_id": result.agent_response.agent_id,
                "composite_score": result.scores.composite_score,
                "instruction_following": result.scores.instruction_following,
                "hallucination_detection": result.scores.hallucination_detection,
                "assumption_control": result.scores.assumption_control,
                "coherence_accuracy": result.scores.coherence_accuracy,
                "processing_time": result.processing_time,
                "evaluation_timestamp": result.evaluation_timestamp.isoformat()
            })
        
        return leaderboard
    
    def _create_error_result(self, agent_response: AgentResponse, 
                           error_msg: str, processing_time: float) -> EvaluationResult:
        """Create error result for failed evaluations"""
        error_scores = EvaluationScores(
            instruction_following=0.0,
            hallucination_detection=0.0,
            assumption_control=0.0,
            coherence_accuracy=0.0,
            composite_score=0.0,
            confidence_intervals={}
        )
        
        error_feedback = {
            "error": error_msg,
            "evaluation_metadata": {
                "evaluation_time": processing_time,
                "error_occurred": True
            }
        }
        
        return EvaluationResult(
            agent_response=agent_response,
            scores=error_scores,
            detailed_feedback=error_feedback,
            processing_time=processing_time,
            evaluation_timestamp=datetime.now()
        )
    
    def _create_empty_batch_report(self) -> BatchEvaluationReport:
        """Create empty batch report for no responses"""
        return BatchEvaluationReport(
            total_responses=0,
            processing_time=0.0,
            results=[],
            summary_statistics={},
            leaderboard=[],
            generated_at=datetime.now()
        )
    
    def _get_evaluator_versions(self) -> Dict[str, str]:
        """Get evaluator version information"""
        return {
            "instruction_following": "1.0.0",
            "hallucination_detection": "1.0.0",
            "assumption_control": "1.0.0",
            "coherence_accuracy": "1.0.0"
        }
    
    def get_evaluation_history(self) -> List[EvaluationResult]:
        """Get evaluation history"""
        return self.evaluation_history.copy()
    
    def clear_history(self):
        """Clear evaluation history"""
        self.evaluation_history.clear()
    
    def export_results(self, results: List[EvaluationResult], 
                      format: str = "json") -> str:
        """Export results in specified format"""
        if format.lower() == "json":
            return json.dumps([result.to_dict() for result in results], indent=2)
        elif format.lower() == "csv":
            return self._export_csv(results)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _export_csv(self, results: List[EvaluationResult]) -> str:
        """Export results as CSV"""
        import csv
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow([
            "agent_id", "composite_score", "instruction_following", 
            "hallucination_detection", "assumption_control", "coherence_accuracy",
            "processing_time", "evaluation_timestamp"
        ])
        
        # Write data
        for result in results:
            writer.writerow([
                result.agent_response.agent_id,
                result.scores.composite_score,
                result.scores.instruction_following,
                result.scores.hallucination_detection,
                result.scores.assumption_control,
                result.scores.coherence_accuracy,
                result.processing_time,
                result.evaluation_timestamp.isoformat()
            ])
        
        return output.getvalue()

# Example usage
if __name__ == "__main__":
    from ..core.models import AgentResponse
    from datetime import datetime
    
    # Create sample agent responses
    responses = [
        AgentResponse(
            agent_id="agent_001",
            prompt="List 3 benefits of renewable energy and explain each in detail.",
            response="""1. Environmental Protection: Renewable energy sources produce minimal greenhouse gas emissions, helping combat climate change and reducing air pollution.

2. Economic Benefits: The renewable energy sector creates jobs in manufacturing, installation, and maintenance, while providing long-term cost savings.

3. Energy Independence: Countries can reduce dependence on imported fossil fuels, enhancing national security and economic stability.""",
            metadata={"model": "gpt-3.5-turbo", "temperature": 0.7},
            timestamp=datetime.now()
        ),
        AgentResponse(
            agent_id="agent_002",
            prompt="Explain the causes of climate change.",
            response="Climate change is caused by human activities that increase greenhouse gas concentrations. Burning fossil fuels releases carbon dioxide. Deforestation reduces the Earth's capacity to absorb CO2.",
            metadata={"model": "gpt-4", "temperature": 0.5},
            timestamp=datetime.now()
        )
    ]
    
    # Initialize pipeline
    pipeline = EvaluationPipeline()
    
    # Evaluate single response
    print("Evaluating single response...")
    result = pipeline.evaluate_single(responses[0])
    print(f"Composite Score: {result.scores.composite_score:.3f}")
    print(f"Processing Time: {result.processing_time:.2f}s")
    
    # Evaluate batch
    print("\nEvaluating batch...")
    batch_report = pipeline.evaluate_batch(responses)
    print(f"Total Responses: {batch_report.total_responses}")
    print(f"Average Composite Score: {batch_report.summary_statistics['composite_score']['mean']:.3f}")
    print(f"Processing Time: {batch_report.processing_time:.2f}s")
    
    # Show leaderboard
    print("\nLeaderboard:")
    for entry in batch_report.leaderboard:
        print(f"Rank {entry['rank']}: {entry['agent_id']} - {entry['composite_score']:.3f}")
