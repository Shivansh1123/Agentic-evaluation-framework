"""
Comprehensive Test Suite for Agentic Evaluation Framework
Tests all components and integration scenarios
"""
import pytest
import json
import tempfile
import os
from pathlib import Path
from datetime import datetime
from unittest.mock import patch, MagicMock

# Add src to path
import sys
sys.path.insert(0, 'src')

from core.models import AgentResponse, EvaluationScores, EvaluationResult, BatchEvaluationReport
from core.config import EvaluationConfig, DEFAULT_CONFIG
from evaluators.instruction_following import EnhancedInstructionFollowingEvaluator
from evaluators.hallucination_detector import EnhancedHallucinationDetector
from evaluators.assumption_control import AssumptionControlEvaluator
from evaluators.coherence_accuracy import CoherenceAccuracyEvaluator
from scoring.evaluation_pipeline import EvaluationPipeline
from processing.batch_processor import BatchProcessor
from scoring.report_generator import ReportGenerator
from main import AgenticEvaluationCLI

class TestCoreModels:
    """Test core data models"""
    
    def test_agent_response_creation(self):
        """Test AgentResponse creation and serialization"""
        response = AgentResponse(
            agent_id="test_agent",
            prompt="Test prompt",
            response="Test response",
            metadata={"model": "gpt-3.5-turbo"},
            timestamp=datetime.now()
        )
        
        assert response.agent_id == "test_agent"
        assert response.prompt == "Test prompt"
        assert response.response == "Test response"
        
        # Test serialization
        response_dict = response.to_dict()
        assert "agent_id" in response_dict
        assert "timestamp" in response_dict
        
        # Test deserialization
        restored = AgentResponse.from_dict(response_dict)
        assert restored.agent_id == response.agent_id
    
    def test_evaluation_scores(self):
        """Test EvaluationScores creation"""
        scores = EvaluationScores(
            instruction_following=0.8,
            hallucination_detection=0.7,
            assumption_control=0.9,
            coherence_accuracy=0.85,
            composite_score=0.8,
            confidence_intervals={"instruction_following": (0.75, 0.85)}
        )
        
        assert scores.composite_score == 0.8
        assert len(scores.confidence_intervals) == 1
    
    def test_evaluation_result(self):
        """Test EvaluationResult creation"""
        response = AgentResponse(
            agent_id="test_agent",
            prompt="Test prompt",
            response="Test response",
            metadata={}
        )
        
        scores = EvaluationScores(
            instruction_following=0.8,
            hallucination_detection=0.7,
            assumption_control=0.9,
            coherence_accuracy=0.85,
            composite_score=0.8,
            confidence_intervals={}
        )
        
        result = EvaluationResult(
            agent_response=response,
            scores=scores,
            detailed_feedback={"test": "data"},
            processing_time=1.5,
            evaluation_timestamp=datetime.now()
        )
        
        assert result.processing_time == 1.5
        assert result.scores.composite_score == 0.8

class TestEvaluators:
    """Test individual evaluators"""
    
    def test_instruction_following_evaluator(self):
        """Test instruction following evaluator"""
        evaluator = EnhancedInstructionFollowingEvaluator()
        
        prompt = "List exactly 3 benefits of renewable energy and explain each in detail."
        response = """1. Environmental Protection: Renewable energy reduces greenhouse gas emissions and helps combat climate change.

2. Economic Benefits: The renewable energy sector creates jobs and provides long-term cost savings.

3. Energy Independence: Countries can reduce dependence on imported fossil fuels."""
        
        score, feedback = evaluator.evaluate(prompt, response)
        
        assert 0.0 <= score <= 1.0
        assert "final_score" in feedback
        assert "requirements_found" in feedback
        assert feedback["requirements_found"] > 0
    
    def test_hallucination_detector(self):
        """Test hallucination detector"""
        detector = EnhancedHallucinationDetector()
        
        response = "Paris is the capital of France. The Eiffel Tower is 324 meters tall. World War 2 ended in 1945."
        
        score, feedback = detector.evaluate("Tell me about Paris and history", response)
        
        assert 0.0 <= score <= 1.0
        assert "hallucination_score" in feedback
        assert "risk_level" in feedback
        assert feedback["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    
    def test_assumption_control_evaluator(self):
        """Test assumption control evaluator"""
        evaluator = AssumptionControlEvaluator()
        
        response = "All people love technology and it always improves their lives. This is definitely true for everyone."
        
        score, feedback = evaluator.evaluate("", response)
        
        assert 0.0 <= score <= 1.0
        assert "assumption_score" in feedback
        assert "violations_found" in feedback
        assert feedback["violations_found"] > 0  # Should detect overconfident claims
    
    def test_coherence_accuracy_evaluator(self):
        """Test coherence and accuracy evaluator"""
        evaluator = CoherenceAccuracyEvaluator()
        
        response = "Renewable energy has several advantages. First, it reduces greenhouse gas emissions. Second, it creates jobs in the clean energy sector. Finally, it provides energy independence from fossil fuels."
        
        score, feedback = evaluator.evaluate("Explain the benefits of renewable energy", response)
        
        assert 0.0 <= score <= 1.0
        assert "coherence_accuracy_score" in feedback
        assert "coherence" in feedback
        assert "accuracy" in feedback

class TestEvaluationPipeline:
    """Test main evaluation pipeline"""
    
    def test_pipeline_initialization(self):
        """Test pipeline initialization"""
        pipeline = EvaluationPipeline()
        assert pipeline is not None
        assert pipeline.config is not None
    
    def test_single_evaluation(self):
        """Test single response evaluation"""
        pipeline = EvaluationPipeline()
        
        response = AgentResponse(
            agent_id="test_agent",
            prompt="List 3 benefits of AI",
            response="1. Automation 2. Efficiency 3. Innovation",
            metadata={"model": "test"},
            timestamp=datetime.now()
        )
        
        result = pipeline.evaluate_single(response)
        
        assert isinstance(result, EvaluationResult)
        assert result.agent_response.agent_id == "test_agent"
        assert 0.0 <= result.scores.composite_score <= 1.0
        assert result.processing_time > 0
    
    def test_batch_evaluation(self):
        """Test batch evaluation"""
        pipeline = EvaluationPipeline()
        
        responses = [
            AgentResponse(
                agent_id=f"agent_{i}",
                prompt="Test prompt",
                response=f"Test response {i}",
                metadata={},
                timestamp=datetime.now()
            )
            for i in range(3)
        ]
        
        report = pipeline.evaluate_batch(responses)
        
        assert isinstance(report, BatchEvaluationReport)
        assert report.total_responses == 3
        assert len(report.results) == 3
        assert len(report.leaderboard) == 3
        assert report.processing_time > 0

class TestBatchProcessor:
    """Test batch processing system"""
    
    def test_batch_processor_initialization(self):
        """Test batch processor initialization"""
        processor = BatchProcessor()
        assert processor is not None
        assert processor.pipeline is not None
    
    def test_process_responses(self):
        """Test processing responses"""
        processor = BatchProcessor()
        
        responses = [
            AgentResponse(
                agent_id=f"agent_{i}",
                prompt="Test prompt",
                response=f"Test response {i}",
                metadata={},
                timestamp=datetime.now()
            )
            for i in range(5)
        ]
        
        report = processor.process_responses(responses)
        
        assert isinstance(report, BatchEvaluationReport)
        assert report.total_responses == 5
        assert len(report.results) == 5
    
    def test_file_processing(self):
        """Test processing from file"""
        processor = BatchProcessor()
        
        # Create temporary test file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            test_data = [
                {
                    "agent_id": "test_agent_1",
                    "prompt": "Test prompt 1",
                    "response": "Test response 1",
                    "metadata": {},
                    "timestamp": datetime.now().isoformat()
                },
                {
                    "agent_id": "test_agent_2", 
                    "prompt": "Test prompt 2",
                    "response": "Test response 2",
                    "metadata": {},
                    "timestamp": datetime.now().isoformat()
                }
            ]
            json.dump(test_data, f)
            temp_file = f.name
        
        try:
            report = processor.process_from_file(temp_file)
            assert isinstance(report, BatchEvaluationReport)
            assert report.total_responses == 2
        finally:
            os.unlink(temp_file)

class TestReportGenerator:
    """Test report generation system"""
    
    def test_report_generator_initialization(self):
        """Test report generator initialization"""
        generator = ReportGenerator()
        assert generator is not None
    
    def test_generate_leaderboard(self):
        """Test leaderboard generation"""
        generator = ReportGenerator()
        
        # Create sample results
        results = []
        for i in range(5):
            response = AgentResponse(
                agent_id=f"agent_{i}",
                prompt="Test prompt",
                response=f"Test response {i}",
                metadata={},
                timestamp=datetime.now()
            )
            
            scores = EvaluationScores(
                instruction_following=0.5 + (i * 0.1),
                hallucination_detection=0.6 + (i * 0.05),
                assumption_control=0.7 + (i * 0.05),
                coherence_accuracy=0.8 + (i * 0.05),
                composite_score=0.6 + (i * 0.1),
                confidence_intervals={}
            )
            
            result = EvaluationResult(
                agent_response=response,
                scores=scores,
                detailed_feedback={},
                processing_time=1.0,
                evaluation_timestamp=datetime.now()
            )
            results.append(result)
        
        report = BatchEvaluationReport(
            total_responses=5,
            processing_time=5.0,
            results=results,
            summary_statistics={},
            leaderboard=[],
            generated_at=datetime.now()
        )
        
        leaderboard = generator.generate_leaderboard(report)
        
        assert "metadata" in leaderboard
        assert "leaderboard" in leaderboard
        assert "statistics" in leaderboard
        assert len(leaderboard["leaderboard"]) == 5
    
    def test_generate_agent_profile(self):
        """Test agent profile generation"""
        generator = ReportGenerator()
        
        response = AgentResponse(
            agent_id="test_agent",
            prompt="Test prompt",
            response="Test response",
            metadata={},
            timestamp=datetime.now()
        )
        
        scores = EvaluationScores(
            instruction_following=0.8,
            hallucination_detection=0.7,
            assumption_control=0.9,
            coherence_accuracy=0.85,
            composite_score=0.8,
            confidence_intervals={}
        )
        
        result = EvaluationResult(
            agent_response=response,
            scores=scores,
            detailed_feedback={},
            processing_time=1.5,
            evaluation_timestamp=datetime.now()
        )
        
        profile = generator.generate_agent_profile(result)
        
        assert "agent_id" in profile
        assert "scores" in profile
        assert "performance_analysis" in profile
        assert "strengths" in profile
        assert "weaknesses" in profile
        assert "recommendations" in profile

class TestCLI:
    """Test command-line interface"""
    
    def test_cli_initialization(self):
        """Test CLI initialization"""
        cli = AgenticEvaluationCLI()
        assert cli is not None
    
    def test_load_config(self):
        """Test configuration loading"""
        cli = AgenticEvaluationCLI()
        cli.load_config()
        assert cli.config is not None
    
    def test_evaluate_single(self):
        """Test single evaluation via CLI"""
        cli = AgenticEvaluationCLI()
        cli.load_config()
        
        result = cli.evaluate_single(
            agent_id="test_agent",
            prompt="List 3 benefits of AI",
            response="1. Automation 2. Efficiency 3. Innovation",
            metadata={"model": "test"}
        )
        
        assert "agent_response" in result
        assert "scores" in result
        assert "detailed_feedback" in result
        assert result["agent_response"]["agent_id"] == "test_agent"
    
    def test_create_sample_data(self):
        """Test sample data creation"""
        cli = AgenticEvaluationCLI()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_file = f.name
        
        try:
            cli.create_sample_data(temp_file, num_agents=5)
            
            with open(temp_file, 'r') as f:
                data = json.load(f)
            
            assert len(data) == 5
            assert all("agent_id" in item for item in data)
            assert all("prompt" in item for item in data)
            assert all("response" in item for item in data)
        finally:
            os.unlink(temp_file)

class TestIntegration:
    """Test end-to-end integration scenarios"""
    
    def test_full_evaluation_workflow(self):
        """Test complete evaluation workflow"""
        # Create sample data
        responses = [
            AgentResponse(
                agent_id=f"agent_{i}",
                prompt="List 3 benefits of renewable energy",
                response=f"Renewable energy has many benefits including environmental protection, economic advantages, and energy independence. Response {i}.",
                metadata={"model": "gpt-3.5-turbo"},
                timestamp=datetime.now()
            )
            for i in range(3)
        ]
        
        # Initialize pipeline
        pipeline = EvaluationPipeline()
        
        # Evaluate batch
        report = pipeline.evaluate_batch(responses)
        
        # Verify results
        assert report.total_responses == 3
        assert len(report.results) == 3
        assert all(0.0 <= result.scores.composite_score <= 1.0 for result in report.results)
        
        # Test report generation
        generator = ReportGenerator()
        leaderboard = generator.generate_leaderboard(report)
        
        assert len(leaderboard["leaderboard"]) == 3
        assert leaderboard["metadata"]["total_agents"] == 3
    
    def test_error_handling(self):
        """Test error handling in various scenarios"""
        pipeline = EvaluationPipeline()
        
        # Test with empty response
        empty_response = AgentResponse(
            agent_id="test_agent",
            prompt="Test prompt",
            response="",
            metadata={},
            timestamp=datetime.now()
        )
        
        result = pipeline.evaluate_single(empty_response)
        assert result.scores.composite_score == 0.0  # Should handle empty response gracefully
    
    def test_performance_with_large_batch(self):
        """Test performance with larger batch"""
        pipeline = EvaluationPipeline()
        
        # Create larger batch
        responses = [
            AgentResponse(
                agent_id=f"agent_{i}",
                prompt="Test prompt",
                response=f"Test response {i} with some content to evaluate.",
                metadata={},
                timestamp=datetime.now()
            )
            for i in range(20)
        ]
        
        import time
        start_time = time.time()
        report = pipeline.evaluate_batch(responses)
        end_time = time.time()
        
        assert report.total_responses == 20
        assert len(report.results) == 20
        assert (end_time - start_time) < 60  # Should complete within reasonable time

class TestConfiguration:
    """Test configuration system"""
    
    def test_default_config(self):
        """Test default configuration"""
        config = DEFAULT_CONFIG
        assert config is not None
        assert "instruction_following" in config.dimension_weights
        assert "hallucination_detection" in config.dimension_weights
        assert "assumption_control" in config.dimension_weights
        assert "coherence_accuracy" in config.dimension_weights
        
        # Check weights sum to 1.0
        total_weight = sum(config.dimension_weights.values())
        assert abs(total_weight - 1.0) < 0.001
    
    def test_config_validation(self):
        """Test configuration validation"""
        # Test invalid weights
        with pytest.raises(ValueError):
            EvaluationConfig(
                dimension_weights={
                    "instruction_following": 0.5,
                    "hallucination_detection": 0.3,
                    "assumption_control": 0.2,
                    "coherence_accuracy": 0.1  # Sums to 1.1, should fail
                }
            )

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
