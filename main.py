#!/usr/bin/env python3
"""
Agentic Evaluation Framework - Main Entry Point
A comprehensive framework for evaluating AI agents across multiple dimensions
"""
import sys
import os
import json
import argparse
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
import logging

# Add src to path
sys.path.insert(0, 'src')

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("AgenticEvaluationFramework")

class AgenticEvaluationFramework:
    """Main framework for evaluating AI agents across multiple dimensions"""
    
    def __init__(self, max_workers: int = None, use_llm_judges: bool = False):
        """Initialize the framework"""
        self.max_workers = max_workers or min(cpu_count(), 8)
        self.use_llm_judges = use_llm_judges
        self.evaluators = {}
        self.analysis_tools = {}
        self.visualization_tools = {}
        self.llm_judges = {}
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize all framework components"""
        try:
            # Core evaluators
            from evaluators.instruction_following import EnhancedInstructionFollowingEvaluator
            from evaluators.hallucination_detector import EnhancedHallucinationDetector
            from evaluators.assumption_control import AssumptionControlEvaluator
            from evaluators.coherence_accuracy import CoherenceAccuracyEvaluator
            
            self.evaluators = {
                'instruction_following': EnhancedInstructionFollowingEvaluator(),
                'hallucination_detection': EnhancedHallucinationDetector(),
                'assumption_control': AssumptionControlEvaluator(),
                'coherence_accuracy': CoherenceAccuracyEvaluator()
            }
            
            # Analysis tools
            from analysis.explainability import ExplainabilityAnalyzer
            self.analysis_tools['explainability'] = ExplainabilityAnalyzer()
            
            # Visualization tools
            from visualization.dashboard import EvaluationDashboard
            self.visualization_tools['dashboard'] = EvaluationDashboard()
            
            # Domain-specific evaluators
            from evaluators.domain_specific import QAEvaluator, SummarizationEvaluator, ReasoningEvaluator
            self.evaluators.update({
                'qa': QAEvaluator(),
                'summarization': SummarizationEvaluator(),
                'reasoning': ReasoningEvaluator()
            })
            
            # LLM Judges (if enabled) - Now using Gemini
            if self.use_llm_judges:
                try:
                    from evaluators.gemini_llm_adapter import create_gemini_judge_ensemble
                    import os
                    
                    # Get Gemini API key from environment
                    gemini_api_key = os.getenv('GEMINI_API_KEY')
                    if not gemini_api_key:
                        logger.warning("GEMINI_API_KEY not found in environment. LLM judges disabled.")
                        self.use_llm_judges = False
                    else:
                        # Create Gemini judge ensemble
                        self.llm_judge_ensemble = create_gemini_judge_ensemble(gemini_api_key, "gemini-1.5-flash")
                        logger.info("Gemini LLM judge initialized successfully")
                except Exception as e:
                    logger.warning(f"Could not initialize Gemini LLM judge: {e}")
                    self.use_llm_judges = False
            
            logger.info("All components initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing components: {e}")
            raise
    
    def evaluate_single(self, prompt: str, response: str, 
                       agent_id: str = "single_agent", 
                       metadata: Dict[str, Any] = None,
                       domain: str = None) -> Dict[str, Any]:
        """Evaluate a single response"""
        
        logger.info(f"Evaluating single response from {agent_id}")
        start_time = time.time()
        
        try:
            # Run core evaluations
            evaluation_results = {}
            detailed_feedback = {}
            
            for dimension, evaluator in self.evaluators.items():
                if dimension in ['qa', 'summarization', 'reasoning']:
                    # Domain-specific evaluation
                    if domain == dimension or domain is None:
                        try:
                            if dimension == 'qa':
                                score, feedback = evaluator.evaluate(prompt, response, metadata)
                            elif dimension == 'summarization':
                                score, feedback = evaluator.evaluate(response, response, metadata)
                            elif dimension == 'reasoning':
                                score, feedback = evaluator.evaluate(prompt, response, metadata)
                            
                            evaluation_results[dimension] = score
                            detailed_feedback[dimension] = feedback
                        except Exception as e:
                            logger.warning(f"Domain-specific evaluation failed for {dimension}: {e}")
                            evaluation_results[dimension] = 0.5
                            detailed_feedback[dimension] = {"error": str(e)}
                else:
                    # Core evaluation
                    try:
                        score, feedback = evaluator.evaluate(prompt, response, metadata)
                        evaluation_results[dimension] = score
                        detailed_feedback[dimension] = feedback
                    except Exception as e:
                        logger.warning(f"Core evaluation failed for {dimension}: {e}")
                        evaluation_results[dimension] = 0.5
                        detailed_feedback[dimension] = {"error": str(e)}
            
            # Calculate composite score
            weights = {
                'instruction_following': 0.3,
                'hallucination_detection': 0.3,
                'assumption_control': 0.2,
                'coherence_accuracy': 0.2
            }
            
            composite_score = sum(
                evaluation_results.get(dim, 0.0) * weight 
                for dim, weight in weights.items()
            )
            
            # Convert hallucination detection to accuracy score
            if 'hallucination_detection' in evaluation_results:
                evaluation_results['hallucination_detection'] = 1.0 - evaluation_results['hallucination_detection']
            
            evaluation_results['composite_score'] = composite_score
            
            # Create evaluation result
            evaluation_result = {
                "agent_response": {
                    "agent_id": agent_id,
                    "prompt": prompt,
                    "response": response,
                    "metadata": metadata or {},
                    "timestamp": datetime.now().isoformat()
                },
                "scores": evaluation_results,
                "detailed_feedback": detailed_feedback,
                "processing_time": time.time() - start_time,
                "evaluation_timestamp": datetime.now().isoformat()
            }
            
            # Add LLM judge evaluation if enabled
            if self.use_llm_judges and hasattr(self, 'llm_judge_ensemble'):
                try:
                    import asyncio
                    llm_consensus = asyncio.run(self.llm_judge_ensemble.evaluate_consensus(
                        prompt, response, 
                        "Evaluate the response for quality, accuracy, and adherence to the prompt.",
                        metadata
                    ))
                    evaluation_result['llm_judge'] = {
                        "score": llm_consensus.final_score,
                        "reasoning": llm_consensus.reasoning,
                        "confidence": llm_consensus.consensus_confidence,
                        "disagreement": llm_consensus.disagreement_level
                    }
                except Exception as e:
                    logger.warning(f"LLM judge evaluation failed for {agent_id}: {e}")
                    evaluation_result['llm_judge'] = {"error": str(e)}
            
            # Add explanation
            try:
                explanation = self.analysis_tools['explainability'].analyze_evaluation_result(
                    evaluation_result, detailed_feedback
                )
                evaluation_result['explanation'] = {
                    "overall_assessment": explanation.overall_assessment,
                    "score_explanations": [
                        {
                            "dimension": exp.dimension,
                            "score": exp.score,
                            "strengths": exp.strengths,
                            "weaknesses": exp.weaknesses,
                            "recommendations": exp.recommendations
                        } for exp in explanation.score_explanations
                    ],
                    "failure_points": [
                        {
                            "dimension": fp.dimension,
                            "issue_type": fp.issue_type,
                            "severity": fp.severity,
                            "description": fp.description
                        } for fp in explanation.failure_points
                    ],
                    "improvement_recommendations": [
                        {
                            "priority": rec.priority,
                            "title": rec.title,
                            "description": rec.description,
                            "actions": rec.specific_actions
                        } for rec in explanation.improvement_recommendations
                    ]
                }
            except Exception as e:
                logger.warning(f"Could not generate explanation for {agent_id}: {e}")
                evaluation_result['explanation'] = {"error": str(e)}
            
            logger.info(f"Single evaluation completed in {time.time() - start_time:.2f}s")
            return evaluation_result
            
        except Exception as e:
            logger.error(f"Error in single evaluation: {e}")
            return {
                "error": str(e),
                "agent_id": agent_id,
                "processing_time": time.time() - start_time
            }
    
    def evaluate_batch(self, responses: List[Dict[str, Any]], 
                      parallel: bool = True) -> Dict[str, Any]:
        """Evaluate a batch of responses using parallel processing"""
        
        logger.info(f"Evaluating batch of {len(responses)} responses using {'parallel' if parallel else 'sequential'} processing")
        start_time = time.time()
        
        try:
            evaluation_results = []
            successful_evaluations = 0
            failed_evaluations = 0
            
            if parallel and len(responses) > 1:
                # Parallel processing using ThreadPoolExecutor
                logger.info(f"Using {self.max_workers} workers for parallel processing")
                
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    # Submit all tasks
                    future_to_response = {
                        executor.submit(self._evaluate_single_worker, response_data): response_data
                        for response_data in responses
                    }
                    
                    # Process completed tasks
                    completed = 0
                    for future in as_completed(future_to_response):
                        response_data = future_to_response[future]
                        try:
                            result = future.result()
                            
                            if 'error' not in result:
                                evaluation_results.append(result)
                                successful_evaluations += 1
                            else:
                                failed_evaluations += 1
                                logger.warning(f"Failed to evaluate {response_data.get('agent_id', 'unknown')}: {result.get('error', 'Unknown error')}")
                            
                            completed += 1
                            # Progress logging
                            if completed % 100 == 0 or completed == len(responses):
                                logger.info(f"Processed {completed}/{len(responses)} responses")
                                
                        except Exception as e:
                            logger.error(f"Error processing response {response_data.get('agent_id', 'unknown')}: {e}")
                            failed_evaluations += 1
                            completed += 1
            else:
                # Sequential processing (fallback or for small batches)
                logger.info("Using sequential processing")
                for i, response_data in enumerate(responses):
                    try:
                        result = self._evaluate_single_worker(response_data)
                        
                        if 'error' not in result:
                            evaluation_results.append(result)
                            successful_evaluations += 1
                        else:
                            failed_evaluations += 1
                            logger.warning(f"Failed to evaluate {response_data.get('agent_id', f'agent_{i:04d}')}: {result.get('error', 'Unknown error')}")
                        
                        # Progress logging
                        if (i + 1) % 100 == 0:
                            logger.info(f"Processed {i + 1}/{len(responses)} responses")
                    
                    except Exception as e:
                        logger.error(f"Error processing response {i}: {e}")
                        failed_evaluations += 1
            
            # Generate batch analysis
            batch_analysis = self._generate_batch_analysis(evaluation_results)
            
            # Generate leaderboard
            leaderboard = self._generate_leaderboard(evaluation_results)
            
            # Generate statistics
            statistics = self._generate_statistics(evaluation_results)
            
            # Generate visualization
            visualization = None
            if evaluation_results:
                try:
                    dashboard_file = self.visualization_tools['dashboard'].create_dashboard_html(
                        evaluation_results, f"batch_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                    )
                    visualization = {
                        "dashboard_file": dashboard_file,
                        "status": "generated"
                    }
                except Exception as e:
                    logger.warning(f"Could not generate batch visualization: {e}")
                    visualization = {"error": str(e)}
            
            # Create batch result
            batch_result = {
                "batch_info": {
                    "total_responses": len(responses),
                    "successful_evaluations": successful_evaluations,
                    "failed_evaluations": failed_evaluations,
                    "processing_time": time.time() - start_time,
                    "evaluation_timestamp": datetime.now().isoformat()
                },
                "evaluation_results": evaluation_results,
                "batch_analysis": batch_analysis,
                "leaderboard": leaderboard,
                "statistics": statistics,
                "visualization": visualization
            }
            
            # Save results
            output_file = f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(output_file, 'w') as f:
                json.dump(batch_result, f, indent=2, default=str)
            batch_result["output_file"] = output_file
            
            logger.info(f"Batch evaluation completed: {successful_evaluations} successful, {failed_evaluations} failed")
            return batch_result
            
        except Exception as e:
            logger.error(f"Error in batch evaluation: {e}")
            return {
                "error": str(e),
                "batch_info": {
                    "total_responses": len(responses),
                    "processing_time": time.time() - start_time
                }
            }
    
    def _evaluate_single_worker(self, response_data: Dict[str, Any]) -> Dict[str, Any]:
        """Worker function for parallel processing"""
        try:
            # Extract response data
            prompt = response_data.get('prompt', '')
            response = response_data.get('response', '')
            agent_id = response_data.get('agent_id', 'unknown')
            metadata = response_data.get('metadata', {})
            domain = response_data.get('domain', None)
            
            # Run core evaluations
            evaluation_results = {}
            detailed_feedback = {}
            
            for dimension, evaluator in self.evaluators.items():
                if dimension in ['qa', 'summarization', 'reasoning']:
                    # Domain-specific evaluation
                    if domain == dimension or domain is None:
                        try:
                            if dimension == 'qa':
                                score, feedback = evaluator.evaluate(prompt, response, metadata)
                            elif dimension == 'summarization':
                                score, feedback = evaluator.evaluate(response, response, metadata)
                            elif dimension == 'reasoning':
                                score, feedback = evaluator.evaluate(prompt, response, metadata)
                            
                            evaluation_results[dimension] = score
                            detailed_feedback[dimension] = feedback
                        except Exception as e:
                            logger.warning(f"Domain-specific evaluation failed for {dimension}: {e}")
                            evaluation_results[dimension] = 0.5
                            detailed_feedback[dimension] = {"error": str(e)}
                else:
                    # Core evaluation
                    try:
                        score, feedback = evaluator.evaluate(prompt, response, metadata)
                        evaluation_results[dimension] = score
                        detailed_feedback[dimension] = feedback
                    except Exception as e:
                        logger.warning(f"Core evaluation failed for {dimension}: {e}")
                        evaluation_results[dimension] = 0.5
                        detailed_feedback[dimension] = {"error": str(e)}
            
            # Calculate composite score
            weights = {
                'instruction_following': 0.3,
                'hallucination_detection': 0.3,
                'assumption_control': 0.2,
                'coherence_accuracy': 0.2
            }
            
            composite_score = sum(
                evaluation_results.get(dim, 0.0) * weight 
                for dim, weight in weights.items()
            )
            
            # Convert hallucination detection to accuracy score
            if 'hallucination_detection' in evaluation_results:
                evaluation_results['hallucination_detection'] = 1.0 - evaluation_results['hallucination_detection']
            
            evaluation_results['composite_score'] = composite_score
            
            # Create evaluation result
            evaluation_result = {
                "agent_response": {
                    "agent_id": agent_id,
                    "prompt": prompt,
                    "response": response,
                    "metadata": metadata or {},
                    "timestamp": datetime.now().isoformat()
                },
                "scores": evaluation_results,
                "detailed_feedback": detailed_feedback,
                "processing_time": 0.0,
                "evaluation_timestamp": datetime.now().isoformat()
            }
            
            # Add LLM judge evaluation if enabled
            if self.use_llm_judges and hasattr(self, 'llm_judge_ensemble'):
                try:
                    import asyncio
                    llm_consensus = asyncio.run(self.llm_judge_ensemble.evaluate_consensus(
                        prompt, response, 
                        "Evaluate the response for quality, accuracy, and adherence to the prompt.",
                        metadata
                    ))
                    evaluation_result['llm_judge'] = {
                        "score": llm_consensus.final_score,
                        "reasoning": llm_consensus.reasoning,
                        "confidence": llm_consensus.consensus_confidence,
                        "disagreement": llm_consensus.disagreement_level
                    }
                except Exception as e:
                    logger.warning(f"LLM judge evaluation failed for {agent_id}: {e}")
                    evaluation_result['llm_judge'] = {"error": str(e)}
            
            # Add explanation
            try:
                explanation = self.analysis_tools['explainability'].analyze_evaluation_result(
                    evaluation_result, detailed_feedback
                )
                evaluation_result['explanation'] = {
                    "overall_assessment": explanation.overall_assessment,
                    "score_explanations": [
                        {
                            "dimension": exp.dimension,
                            "score": exp.score,
                            "strengths": exp.strengths,
                            "weaknesses": exp.weaknesses,
                            "recommendations": exp.recommendations
                        } for exp in explanation.score_explanations
                    ],
                    "failure_points": [
                        {
                            "dimension": fp.dimension,
                            "issue_type": fp.issue_type,
                            "severity": fp.severity,
                            "description": fp.description
                        } for fp in explanation.failure_points
                    ],
                    "improvement_recommendations": [
                        {
                            "priority": rec.priority,
                            "title": rec.title,
                            "description": rec.description,
                            "actions": rec.specific_actions
                        } for rec in explanation.improvement_recommendations
                    ]
                }
            except Exception as e:
                logger.warning(f"Could not generate explanation for {agent_id}: {e}")
                evaluation_result['explanation'] = {"error": str(e)}
            
            return evaluation_result
            
        except Exception as e:
            logger.error(f"Error in worker evaluation for {response_data.get('agent_id', 'unknown')}: {e}")
            return {
                "error": str(e),
                "agent_id": response_data.get('agent_id', 'unknown'),
                "processing_time": 0.0
            }
    
    def _generate_batch_analysis(self, evaluation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate comprehensive batch analysis"""
        
        if not evaluation_results:
            return {"error": "No successful evaluations to analyze"}
        
        # Extract scores
        composite_scores = [r['scores']['composite_score'] for r in evaluation_results]
        dimension_scores = {
            'instruction_following': [r['scores'].get('instruction_following', 0) for r in evaluation_results],
            'hallucination_detection': [r['scores'].get('hallucination_detection', 0) for r in evaluation_results],
            'assumption_control': [r['scores'].get('assumption_control', 0) for r in evaluation_results],
            'coherence_accuracy': [r['scores'].get('coherence_accuracy', 0) for r in evaluation_results]
        }
        
        # Calculate statistics
        analysis = {
            "overall_performance": {
                "average_composite_score": sum(composite_scores) / len(composite_scores),
                "score_distribution": {
                    "excellent": sum(1 for s in composite_scores if s >= 0.8),
                    "good": sum(1 for s in composite_scores if 0.6 <= s < 0.8),
                    "fair": sum(1 for s in composite_scores if 0.4 <= s < 0.6),
                    "poor": sum(1 for s in composite_scores if s < 0.4)
                }
            },
            "dimension_analysis": {}
        }
        
        # Analyze each dimension
        for dimension, scores in dimension_scores.items():
            if scores:
                analysis["dimension_analysis"][dimension] = {
                    "average_score": sum(scores) / len(scores),
                    "min_score": min(scores),
                    "max_score": max(scores),
                    "score_std": (sum((s - sum(scores)/len(scores))**2 for s in scores) / len(scores))**0.5
                }
        
        return analysis
    
    def _generate_leaderboard(self, evaluation_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate leaderboard from evaluation results"""
        
        # Sort by composite score
        sorted_results = sorted(evaluation_results, key=lambda x: x['scores']['composite_score'], reverse=True)
        
        leaderboard = []
        for i, result in enumerate(sorted_results, 1):
            leaderboard.append({
                "rank": i,
                "agent_id": result['agent_response']['agent_id'],
                "composite_score": result['scores']['composite_score'],
                "instruction_following": result['scores'].get('instruction_following', 0),
                "hallucination_detection": result['scores'].get('hallucination_detection', 0),
                "assumption_control": result['scores'].get('assumption_control', 0),
                "coherence_accuracy": result['scores'].get('coherence_accuracy', 0)
            })
        
        return leaderboard
    
    def _generate_statistics(self, evaluation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate comprehensive statistics"""
        
        if not evaluation_results:
            return {"error": "No results to analyze"}
        
        composite_scores = [r['scores']['composite_score'] for r in evaluation_results]
        
        statistics = {
            "summary": {
                "total_evaluations": len(evaluation_results),
                "average_score": sum(composite_scores) / len(composite_scores),
                "median_score": sorted(composite_scores)[len(composite_scores) // 2],
                "min_score": min(composite_scores),
                "max_score": max(composite_scores),
                "score_range": max(composite_scores) - min(composite_scores)
            },
            "performance_distribution": {
                "excellent": sum(1 for s in composite_scores if s >= 0.8),
                "good": sum(1 for s in composite_scores if 0.6 <= s < 0.8),
                "fair": sum(1 for s in composite_scores if 0.4 <= s < 0.6),
                "poor": sum(1 for s in composite_scores if s < 0.4)
            }
        }
        
        return statistics

def create_sample_data(num_responses: int = 100) -> List[Dict[str, Any]]:
    """Create sample data for testing"""
    
    sample_prompts = [
        "List 3 benefits of renewable energy and explain each.",
        "Explain the concept of artificial intelligence.",
        "What are the main challenges in climate change?",
        "Describe the process of photosynthesis.",
        "What is the importance of biodiversity?",
        "Explain how machine learning works.",
        "What are the benefits of exercise?",
        "Describe the water cycle.",
        "What is the role of government in society?",
        "Explain the concept of democracy."
    ]
    
    sample_responses = [
        "Renewable energy has three key benefits: 1) Environmental protection - reduces greenhouse gas emissions. 2) Economic benefits - creates jobs in clean energy sector. 3) Energy independence - reduces reliance on fossil fuels.",
        "AI is a technology that enables machines to perform tasks that typically require human intelligence, such as learning, reasoning, and problem-solving.",
        "Climate change presents several challenges including rising global temperatures, extreme weather events, sea level rise, and ecosystem disruption.",
        "Photosynthesis is the process by which plants convert sunlight, carbon dioxide, and water into glucose and oxygen.",
        "Biodiversity is important because it maintains ecosystem stability, provides resources for humans, and supports genetic diversity.",
        "Machine learning is a subset of AI that enables computers to learn and improve from experience without being explicitly programmed.",
        "Exercise provides numerous benefits including improved cardiovascular health, stronger muscles, better mental health, and increased longevity.",
        "The water cycle is the continuous movement of water through evaporation, condensation, and precipitation processes.",
        "Government plays a crucial role in maintaining law and order, providing public services, and protecting citizens' rights.",
        "Democracy is a system of government where power is vested in the people, who exercise it through elected representatives."
    ]
    
    responses = []
    for i in range(num_responses):
        responses.append({
            "agent_id": f"agent_{i:04d}",
            "prompt": sample_prompts[i % len(sample_prompts)],
            "response": sample_responses[i % len(sample_responses)],
            "metadata": {
                "model": f"model_{i % 3}",
                "temperature": 0.7,
                "timestamp": datetime.now().isoformat()
            }
        })
    
    return responses

def main():
    """Main function with command line interface"""
    
    parser = argparse.ArgumentParser(description="Agentic Evaluation Framework")
    parser.add_argument("--mode", choices=["single", "batch"], required=True, help="Evaluation mode")
    parser.add_argument("--prompt", type=str, help="Prompt for single evaluation")
    parser.add_argument("--response", type=str, help="Response for single evaluation")
    parser.add_argument("--agent-id", type=str, default="single_agent", help="Agent ID for single evaluation")
    parser.add_argument("--input-file", type=str, help="Input file for batch evaluation (JSON)")
    parser.add_argument("--num-samples", type=int, default=100, help="Number of sample responses to generate")
    parser.add_argument("--domain", type=str, choices=["qa", "summarization", "reasoning"], help="Domain for evaluation")
    parser.add_argument("--parallel", action="store_true", default=True, help="Use parallel processing for batch evaluation")
    parser.add_argument("--max-workers", type=int, help="Maximum number of parallel workers")
    parser.add_argument("--use-llm-judges", action="store_true", help="Enable LLM judge evaluation")
    
    args = parser.parse_args()
    
    # Initialize framework
    try:
        framework = AgenticEvaluationFramework(
            max_workers=args.max_workers,
            use_llm_judges=args.use_llm_judges
        )
        logger.info(f"Framework initialized successfully with {framework.max_workers} workers")
        if args.use_llm_judges:
            logger.info("LLM judges enabled")
    except Exception as e:
        logger.error(f"Failed to initialize framework: {e}")
        return 1
    
    try:
        if args.mode == "single":
            # Single evaluation
            if not args.prompt or not args.response:
                logger.error("Prompt and response are required for single evaluation")
                return 1
            
            result = framework.evaluate_single(
                prompt=args.prompt,
                response=args.response,
                agent_id=args.agent_id,
                domain=args.domain
            )
            
            print("\n" + "="*70)
            print("SINGLE EVALUATION RESULT")
            print("="*70)
            print(json.dumps(result, indent=2, default=str))
            
        elif args.mode == "batch":
            # Batch evaluation
            if args.input_file:
                # Load from file
                with open(args.input_file, 'r') as f:
                    responses = json.load(f)
            else:
                # Generate sample data
                responses = create_sample_data(args.num_samples)
                print(f"Generated {len(responses)} sample responses")
            
            result = framework.evaluate_batch(
                responses=responses,
                parallel=args.parallel
            )
            
            print("\n" + "="*70)
            print("BATCH EVALUATION RESULT")
            print("="*70)
            print(f"Total Responses: {result['batch_info']['total_responses']}")
            print(f"Successful Evaluations: {result['batch_info']['successful_evaluations']}")
            print(f"Failed Evaluations: {result['batch_info']['failed_evaluations']}")
            print(f"Processing Time: {result['batch_info']['processing_time']:.2f}s")
            
            if 'leaderboard' in result and result['leaderboard']:
                print("\nTOP 10 AGENTS:")
                for agent in result['leaderboard'][:10]:
                    print(f"  {agent['rank']}. {agent['agent_id']}: {agent['composite_score']:.3f}")
            
            if 'statistics' in result and result['statistics']:
                stats = result['statistics'].get('summary', {})
                if stats:
                    print(f"\nSTATISTICS:")
                    print(f"  Average Score: {stats.get('average_score', 0):.3f}")
                    print(f"  Score Range: {stats.get('min_score', 0):.3f} - {stats.get('max_score', 0):.3f}")
            
            if 'output_file' in result:
                print(f"\nResults saved to: {result['output_file']}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        return 1

if __name__ == "__main__":
    exit(main())
