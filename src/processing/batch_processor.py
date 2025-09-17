"""
Batch Processing System for Large-Scale Agent Evaluation
Handles processing of hundreds of agents with thousands of responses
"""
import os
import json
import logging
import time
from typing import Dict, List, Any, Optional, Iterator, Union
from datetime import datetime
from pathlib import Path
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp

from ..core.models import AgentResponse, BatchEvaluationReport
from ..core.config import EvaluationConfig
from ..scoring.evaluation_pipeline import EvaluationPipeline

logger = logging.getLogger(__name__)

class BatchProcessor:
    """Handles large-scale batch processing of agent evaluations"""
    
    def __init__(self, config: Optional[EvaluationConfig] = None, 
                 output_dir: str = "data/results"):
        self.config = config or EvaluationConfig()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize evaluation pipeline
        self.pipeline = EvaluationPipeline(config)
        
        # Processing statistics
        self.stats = {
            "total_processed": 0,
            "successful": 0,
            "failed": 0,
            "start_time": None,
            "end_time": None
        }
    
    def process_from_file(self, input_file: str, 
                         output_file: Optional[str] = None,
                         batch_size: int = 100,
                         max_workers: Optional[int] = None) -> BatchEvaluationReport:
        """Process agent responses from a file"""
        logger.info(f"Starting batch processing from {input_file}")
        
        # Load agent responses
        responses = self._load_responses_from_file(input_file)
        logger.info(f"Loaded {len(responses)} responses")
        
        # Process in batches
        return self.process_responses(
            responses, 
            output_file=output_file,
            batch_size=batch_size,
            max_workers=max_workers
        )
    
    def process_responses(self, responses: List[AgentResponse],
                         output_file: Optional[str] = None,
                         batch_size: int = 100,
                         max_workers: Optional[int] = None) -> BatchEvaluationReport:
        """Process a list of agent responses"""
        self.stats["start_time"] = datetime.now()
        self.stats["total_processed"] = len(responses)
        
        logger.info(f"Processing {len(responses)} responses in batches of {batch_size}")
        
        # Determine optimal number of workers
        if max_workers is None:
            max_workers = min(mp.cpu_count(), len(responses) // 10 + 1)
        
        # Process in batches
        all_results = []
        batch_reports = []
        
        for i in range(0, len(responses), batch_size):
            batch = responses[i:i + batch_size]
            batch_num = i // batch_size + 1
            
            logger.info(f"Processing batch {batch_num} ({len(batch)} responses)")
            
            # Process batch
            batch_report = self._process_batch(batch, max_workers)
            batch_reports.append(batch_report)
            all_results.extend(batch_report.results)
            
            # Save intermediate results
            if output_file:
                self._save_intermediate_results(batch_report, output_file, batch_num)
        
        # Create final report
        final_report = self._merge_batch_reports(batch_reports)
        
        # Save final results
        if output_file:
            self._save_final_results(final_report, output_file)
        
        # Update statistics
        self.stats["end_time"] = datetime.now()
        self.stats["successful"] = len([r for r in all_results if not r.detailed_feedback.get("error")])
        self.stats["failed"] = len([r for r in all_results if r.detailed_feedback.get("error")])
        
        logger.info(f"Batch processing completed. Success: {self.stats['successful']}, Failed: {self.stats['failed']}")
        
        return final_report
    
    def process_streaming(self, response_stream: Iterator[AgentResponse],
                         output_file: str,
                         batch_size: int = 100,
                         max_workers: Optional[int] = None) -> None:
        """Process responses from a streaming source"""
        logger.info("Starting streaming batch processing")
        
        batch = []
        batch_num = 0
        
        for response in response_stream:
            batch.append(response)
            
            if len(batch) >= batch_size:
                batch_num += 1
                logger.info(f"Processing streaming batch {batch_num}")
                
                # Process batch
                batch_report = self._process_batch(batch, max_workers or mp.cpu_count())
                
                # Save results
                self._save_intermediate_results(batch_report, output_file, batch_num)
                
                # Reset batch
                batch = []
        
        # Process remaining responses
        if batch:
            batch_num += 1
            logger.info(f"Processing final streaming batch {batch_num}")
            batch_report = self._process_batch(batch, max_workers or mp.cpu_count())
            self._save_intermediate_results(batch_report, output_file, batch_num)
    
    def _process_batch(self, responses: List[AgentResponse], 
                      max_workers: int) -> BatchEvaluationReport:
        """Process a single batch of responses"""
        start_time = time.time()
        
        # Use parallel processing for large batches
        if len(responses) > 10 and max_workers > 1:
            results = self._process_parallel(responses, max_workers)
        else:
            results = self._process_sequential(responses)
        
        # Calculate batch statistics
        processing_time = time.time() - start_time
        summary_stats = self._calculate_batch_statistics(results)
        leaderboard = self._generate_batch_leaderboard(results)
        
        return BatchEvaluationReport(
            total_responses=len(responses),
            processing_time=processing_time,
            results=results,
            summary_statistics=summary_stats,
            leaderboard=leaderboard,
            generated_at=datetime.now()
        )
    
    def _process_parallel(self, responses: List[AgentResponse], 
                         max_workers: int) -> List[Any]:
        """Process responses in parallel"""
        results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all evaluation tasks
            future_to_response = {
                executor.submit(self.pipeline.evaluate_single, response): response 
                for response in responses
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_response):
                try:
                    result = future.result(timeout=self.config.timeout_seconds)
                    results.append(result)
                except Exception as e:
                    logger.error(f"Error in parallel processing: {e}")
                    response = future_to_response[future]
                    error_result = self._create_error_result(response, str(e))
                    results.append(error_result)
        
        return results
    
    def _process_sequential(self, responses: List[AgentResponse]) -> List[Any]:
        """Process responses sequentially"""
        results = []
        
        for response in responses:
            try:
                result = self.pipeline.evaluate_single(response)
                results.append(result)
            except Exception as e:
                logger.error(f"Error in sequential processing: {e}")
                error_result = self._create_error_result(response, str(e))
                results.append(error_result)
        
        return results
    
    def _load_responses_from_file(self, input_file: str) -> List[AgentResponse]:
        """Load agent responses from various file formats"""
        file_path = Path(input_file)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        
        if file_path.suffix.lower() == '.json':
            return self._load_from_json(input_file)
        elif file_path.suffix.lower() == '.csv':
            return self._load_from_csv(input_file)
        elif file_path.suffix.lower() == '.jsonl':
            return self._load_from_jsonl(input_file)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def _load_from_json(self, file_path: str) -> List[AgentResponse]:
        """Load responses from JSON file"""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            return [AgentResponse.from_dict(item) for item in data]
        else:
            return [AgentResponse.from_dict(data)]
    
    def _load_from_csv(self, file_path: str) -> List[AgentResponse]:
        """Load responses from CSV file"""
        df = pd.read_csv(file_path)
        responses = []
        
        for _, row in df.iterrows():
            response = AgentResponse(
                agent_id=str(row.get('agent_id', 'unknown')),
                prompt=str(row.get('prompt', '')),
                response=str(row.get('response', '')),
                metadata=json.loads(row.get('metadata', '{}')),
                timestamp=datetime.fromisoformat(row.get('timestamp', datetime.now().isoformat()))
            )
            responses.append(response)
        
        return responses
    
    def _load_from_jsonl(self, file_path: str) -> List[AgentResponse]:
        """Load responses from JSONL file"""
        responses = []
        
        with open(file_path, 'r') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    responses.append(AgentResponse.from_dict(data))
        
        return responses
    
    def _save_intermediate_results(self, batch_report: BatchEvaluationReport, 
                                 output_file: str, batch_num: int) -> None:
        """Save intermediate batch results"""
        output_path = Path(output_file)
        intermediate_file = output_path.parent / f"{output_path.stem}_batch_{batch_num}.json"
        
        with open(intermediate_file, 'w') as f:
            json.dump(batch_report.to_dict(), f, indent=2)
        
        logger.info(f"Saved intermediate results to {intermediate_file}")
    
    def _save_final_results(self, report: BatchEvaluationReport, output_file: str) -> None:
        """Save final results"""
        output_path = Path(output_file)
        
        # Save as JSON
        json_file = output_path.with_suffix('.json')
        with open(json_file, 'w') as f:
            json.dump(report.to_dict(), f, indent=2)
        
        # Save as CSV
        csv_file = output_path.with_suffix('.csv')
        self._save_as_csv(report, csv_file)
        
        # Save summary report
        summary_file = output_path.parent / f"{output_path.stem}_summary.json"
        self._save_summary_report(report, summary_file)
        
        logger.info(f"Saved final results to {json_file}, {csv_file}, {summary_file}")
    
    def _save_as_csv(self, report: BatchEvaluationReport, csv_file: str) -> None:
        """Save results as CSV"""
        data = []
        for result in report.results:
            data.append({
                'agent_id': result.agent_response.agent_id,
                'composite_score': result.scores.composite_score,
                'instruction_following': result.scores.instruction_following,
                'hallucination_detection': result.scores.hallucination_detection,
                'assumption_control': result.scores.assumption_control,
                'coherence_accuracy': result.scores.coherence_accuracy,
                'processing_time': result.processing_time,
                'evaluation_timestamp': result.evaluation_timestamp.isoformat()
            })
        
        df = pd.DataFrame(data)
        df.to_csv(csv_file, index=False)
    
    def _save_summary_report(self, report: BatchEvaluationReport, summary_file: str) -> None:
        """Save summary report"""
        summary = {
            "total_responses": report.total_responses,
            "processing_time": report.processing_time,
            "summary_statistics": report.summary_statistics,
            "top_performers": report.leaderboard[:10],
            "processing_stats": self.stats,
            "generated_at": report.generated_at.isoformat()
        }
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def _merge_batch_reports(self, batch_reports: List[BatchEvaluationReport]) -> BatchEvaluationReport:
        """Merge multiple batch reports into a single report"""
        all_results = []
        total_processing_time = 0
        
        for report in batch_reports:
            all_results.extend(report.results)
            total_processing_time += report.processing_time
        
        # Calculate overall statistics
        summary_stats = self._calculate_batch_statistics(all_results)
        leaderboard = self._generate_batch_leaderboard(all_results)
        
        return BatchEvaluationReport(
            total_responses=len(all_results),
            processing_time=total_processing_time,
            results=all_results,
            summary_statistics=summary_stats,
            leaderboard=leaderboard,
            generated_at=datetime.now()
        )
    
    def _calculate_batch_statistics(self, results: List[Any]) -> Dict[str, Any]:
        """Calculate statistics for a batch of results"""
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
    
    def _generate_batch_leaderboard(self, results: List[Any]) -> List[Dict[str, Any]]:
        """Generate leaderboard for batch results"""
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
    
    def _calculate_std_dev(self, scores: List[float]) -> float:
        """Calculate standard deviation"""
        if len(scores) < 2:
            return 0.0
        
        mean = sum(scores) / len(scores)
        variance = sum((x - mean) ** 2 for x in scores) / len(scores)
        return variance ** 0.5
    
    def _create_error_result(self, response: AgentResponse, error_msg: str) -> Any:
        """Create error result for failed evaluations"""
        from ..core.models import EvaluationScores, EvaluationResult
        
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
                "evaluation_time": 0.0,
                "error_occurred": True
            }
        }
        
        return EvaluationResult(
            agent_response=response,
            scores=error_scores,
            detailed_feedback=error_feedback,
            processing_time=0.0,
            evaluation_timestamp=datetime.now()
        )
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return self.stats.copy()
    
    def reset_stats(self):
        """Reset processing statistics"""
        self.stats = {
            "total_processed": 0,
            "successful": 0,
            "failed": 0,
            "start_time": None,
            "end_time": None
        }

# Example usage
if __name__ == "__main__":
    from ..core.models import AgentResponse
    from datetime import datetime
    
    # Create sample data
    responses = [
        AgentResponse(
            agent_id=f"agent_{i:03d}",
            prompt="Explain the benefits of renewable energy",
            response=f"Renewable energy has many benefits including environmental protection, economic advantages, and energy independence. Response {i}.",
            metadata={"model": "gpt-3.5-turbo", "temperature": 0.7},
            timestamp=datetime.now()
        )
        for i in range(1, 11)  # 10 sample responses
    ]
    
    # Initialize batch processor
    processor = BatchProcessor()
    
    # Process responses
    print("Processing batch...")
    report = processor.process_responses(responses, output_file="data/results/batch_test")
    
    print(f"Processed {report.total_responses} responses")
    print(f"Average composite score: {report.summary_statistics['composite_score']['mean']:.3f}")
    print(f"Processing time: {report.processing_time:.2f}s")
    
    # Show top performers
    print("\nTop 3 performers:")
    for entry in report.leaderboard[:3]:
        print(f"Rank {entry['rank']}: {entry['agent_id']} - {entry['composite_score']:.3f}")
