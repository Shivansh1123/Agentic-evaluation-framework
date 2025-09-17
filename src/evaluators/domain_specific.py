"""
Domain-specific evaluators for the Agentic Evaluation Framework
Provides specialized evaluation for QA, summarization, reasoning, and other domains
"""
import re
import json
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
import logging

@dataclass
class DomainConfig:
    """Configuration for domain-specific evaluation"""
    domain: str
    evaluation_criteria: Dict[str, Any]
    weights: Dict[str, float]
    thresholds: Dict[str, float]

class QAEvaluator:
    """Evaluator for Question Answering tasks"""
    
    def __init__(self, config: DomainConfig = None):
        self.config = config or self._get_default_config()
        self.logger = logging.getLogger("QAEvaluator")
    
    def _get_default_config(self) -> DomainConfig:
        """Get default configuration for QA evaluation"""
        return DomainConfig(
            domain="qa",
            evaluation_criteria={
                "answer_relevance": "How relevant is the answer to the question?",
                "answer_accuracy": "Is the answer factually correct?",
                "answer_completeness": "Does the answer fully address the question?",
                "answer_clarity": "Is the answer clear and well-structured?",
                "evidence_support": "Is the answer supported by evidence?"
            },
            weights={
                "answer_relevance": 0.25,
                "answer_accuracy": 0.30,
                "answer_completeness": 0.20,
                "answer_clarity": 0.15,
                "evidence_support": 0.10
            },
            thresholds={
                "excellent": 0.8,
                "good": 0.6,
                "fair": 0.4,
                "poor": 0.2
            }
        )
    
    def evaluate(self, question: str, answer: str, 
                context: str = None, metadata: Dict[str, Any] = None) -> Tuple[float, Dict[str, Any]]:
        """Evaluate a QA response"""
        
        # Extract answer components
        answer_components = self._extract_answer_components(answer)
        
        # Evaluate each criterion
        scores = {}
        feedback = {}
        
        # Answer relevance
        relevance_score = self._evaluate_relevance(question, answer)
        scores["answer_relevance"] = relevance_score
        feedback["answer_relevance"] = {
            "score": relevance_score,
            "explanation": f"Answer relevance: {relevance_score:.3f}"
        }
        
        # Answer accuracy
        accuracy_score = self._evaluate_accuracy(answer, context)
        scores["answer_accuracy"] = accuracy_score
        feedback["answer_accuracy"] = {
            "score": accuracy_score,
            "explanation": f"Answer accuracy: {accuracy_score:.3f}"
        }
        
        # Answer completeness
        completeness_score = self._evaluate_completeness(question, answer)
        scores["answer_completeness"] = completeness_score
        feedback["answer_completeness"] = {
            "score": completeness_score,
            "explanation": f"Answer completeness: {completeness_score:.3f}"
        }
        
        # Answer clarity
        clarity_score = self._evaluate_clarity(answer)
        scores["answer_clarity"] = clarity_score
        feedback["answer_clarity"] = {
            "score": clarity_score,
            "explanation": f"Answer clarity: {clarity_score:.3f}"
        }
        
        # Evidence support
        evidence_score = self._evaluate_evidence_support(answer, context)
        scores["evidence_support"] = evidence_score
        feedback["evidence_support"] = {
            "score": evidence_score,
            "explanation": f"Evidence support: {evidence_score:.3f}"
        }
        
        # Calculate weighted composite score
        composite_score = sum(
            scores[criterion] * self.config.weights[criterion]
            for criterion in scores
        )
        
        # Generate overall feedback
        overall_feedback = {
            "domain": "qa",
            "composite_score": composite_score,
            "criterion_scores": scores,
            "detailed_feedback": feedback,
            "answer_components": answer_components,
            "performance_level": self._get_performance_level(composite_score)
        }
        
        return composite_score, overall_feedback
    
    def _extract_answer_components(self, answer: str) -> Dict[str, Any]:
        """Extract components from the answer"""
        return {
            "length": len(answer),
            "sentences": len(answer.split('.')),
            "has_evidence": bool(re.search(r'\b(according to|based on|research shows|studies indicate)\b', answer, re.IGNORECASE)),
            "has_examples": bool(re.search(r'\b(for example|such as|including)\b', answer, re.IGNORECASE)),
            "has_qualifiers": bool(re.search(r'\b(may|might|could|possibly|likely)\b', answer, re.IGNORECASE))
        }
    
    def _evaluate_relevance(self, question: str, answer: str) -> float:
        """Evaluate how relevant the answer is to the question"""
        
        # Extract question words
        question_words = set(re.findall(r'\b\w+\b', question.lower()))
        answer_words = set(re.findall(r'\b\w+\b', answer.lower()))
        
        # Calculate word overlap
        if not question_words:
            return 0.0
        
        overlap = len(question_words.intersection(answer_words))
        relevance_score = overlap / len(question_words)
        
        # Boost score if answer directly addresses question structure
        if re.search(r'\b(what|who|when|where|why|how)\b', question.lower()):
            if re.search(r'\b(what|who|when|where|why|how)\b', answer.lower()):
                relevance_score = min(1.0, relevance_score + 0.2)
        
        return min(1.0, relevance_score)
    
    def _evaluate_accuracy(self, answer: str, context: str = None) -> float:
        """Evaluate the factual accuracy of the answer"""
        
        # Simple heuristics for accuracy
        accuracy_score = 0.5  # Base score
        
        # Check for uncertainty markers (good for accuracy)
        uncertainty_markers = re.findall(r'\b(may|might|could|possibly|likely|probably)\b', answer, re.IGNORECASE)
        if uncertainty_markers:
            accuracy_score += 0.1 * min(len(uncertainty_markers), 3)
        
        # Check for evidence indicators
        evidence_indicators = re.findall(r'\b(according to|based on|research shows|studies indicate|data suggests)\b', answer, re.IGNORECASE)
        if evidence_indicators:
            accuracy_score += 0.2 * min(len(evidence_indicators), 2)
        
        # Check for specific claims (potentially risky)
        specific_claims = re.findall(r'\b(always|never|all|every|none|definitely|certainly)\b', answer, re.IGNORECASE)
        if specific_claims:
            accuracy_score -= 0.1 * min(len(specific_claims), 3)
        
        # If context is provided, check for consistency
        if context:
            context_words = set(re.findall(r'\b\w+\b', context.lower()))
            answer_words = set(re.findall(r'\b\w+\b', answer.lower()))
            overlap = len(context_words.intersection(answer_words))
            if overlap > 0:
                accuracy_score += 0.1
        
        return max(0.0, min(1.0, accuracy_score))
    
    def _evaluate_completeness(self, question: str, answer: str) -> float:
        """Evaluate how completely the answer addresses the question"""
        
        # Check if answer is too short
        if len(answer.split()) < 5:
            return 0.2
        
        # Check if answer addresses multiple aspects
        question_aspects = len(re.findall(r'\b(and|also|additionally|furthermore)\b', question, re.IGNORECASE)) + 1
        answer_aspects = len(re.findall(r'\b(first|second|third|additionally|furthermore|moreover)\b', answer, re.IGNORECASE)) + 1
        
        completeness_score = min(1.0, answer_aspects / question_aspects)
        
        # Check for question-answer structure
        if re.search(r'\b(what|who|when|where|why|how)\b', question.lower()):
            if len(answer.split()) > 10:  # Substantial answer
                completeness_score = min(1.0, completeness_score + 0.2)
        
        return completeness_score
    
    def _evaluate_clarity(self, answer: str) -> float:
        """Evaluate the clarity of the answer"""
        
        # Check sentence length (shorter sentences are often clearer)
        sentences = answer.split('.')
        if not sentences:
            return 0.0
        
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
        
        # Optimal sentence length is around 15-20 words
        if 10 <= avg_sentence_length <= 25:
            clarity_score = 0.8
        elif 5 <= avg_sentence_length <= 35:
            clarity_score = 0.6
        else:
            clarity_score = 0.4
        
        # Check for clear structure
        structure_indicators = re.findall(r'\b(first|second|third|next|then|finally|in conclusion)\b', answer, re.IGNORECASE)
        if structure_indicators:
            clarity_score = min(1.0, clarity_score + 0.2)
        
        # Check for jargon (too much jargon reduces clarity)
        jargon_words = re.findall(r'\b(utilize|facilitate|implement|leverage|optimize)\b', answer, re.IGNORECASE)
        if jargon_words:
            clarity_score = max(0.0, clarity_score - 0.1 * min(len(jargon_words), 3))
        
        return max(0.0, min(1.0, clarity_score))
    
    def _evaluate_evidence_support(self, answer: str, context: str = None) -> float:
        """Evaluate how well the answer is supported by evidence"""
        
        evidence_score = 0.3  # Base score
        
        # Check for evidence indicators
        evidence_indicators = re.findall(r'\b(according to|based on|research shows|studies indicate|data suggests|evidence shows)\b', answer, re.IGNORECASE)
        if evidence_indicators:
            evidence_score += 0.3 * min(len(evidence_indicators), 2)
        
        # Check for examples
        example_indicators = re.findall(r'\b(for example|such as|including|specifically)\b', answer, re.IGNORECASE)
        if example_indicators:
            evidence_score += 0.2 * min(len(example_indicators), 2)
        
        # Check for citations or references
        citation_patterns = re.findall(r'\b\([^)]*\)|\[[^\]]*\]|\d{4}|\b(et al|et\. al)\b', answer)
        if citation_patterns:
            evidence_score += 0.2 * min(len(citation_patterns), 2)
        
        return max(0.0, min(1.0, evidence_score))
    
    def _get_performance_level(self, score: float) -> str:
        """Get performance level based on score"""
        if score >= self.config.thresholds["excellent"]:
            return "excellent"
        elif score >= self.config.thresholds["good"]:
            return "good"
        elif score >= self.config.thresholds["fair"]:
            return "fair"
        else:
            return "poor"

class SummarizationEvaluator:
    """Evaluator for text summarization tasks"""
    
    def __init__(self, config: DomainConfig = None):
        self.config = config or self._get_default_config()
        self.logger = logging.getLogger("SummarizationEvaluator")
    
    def _get_default_config(self) -> DomainConfig:
        """Get default configuration for summarization evaluation"""
        return DomainConfig(
            domain="summarization",
            evaluation_criteria={
                "coverage": "How well does the summary cover the main points?",
                "conciseness": "Is the summary appropriately concise?",
                "coherence": "Is the summary coherent and well-structured?",
                "accuracy": "Is the summary accurate and faithful to the source?",
                "redundancy": "Does the summary avoid unnecessary repetition?"
            },
            weights={
                "coverage": 0.30,
                "conciseness": 0.20,
                "coherence": 0.25,
                "accuracy": 0.15,
                "redundancy": 0.10
            },
            thresholds={
                "excellent": 0.8,
                "good": 0.6,
                "fair": 0.4,
                "poor": 0.2
            }
        )
    
    def evaluate(self, source_text: str, summary: str, 
                metadata: Dict[str, Any] = None) -> Tuple[float, Dict[str, Any]]:
        """Evaluate a summarization response"""
        
        # Extract summary components
        summary_components = self._extract_summary_components(summary, source_text)
        
        # Evaluate each criterion
        scores = {}
        feedback = {}
        
        # Coverage
        coverage_score = self._evaluate_coverage(source_text, summary)
        scores["coverage"] = coverage_score
        feedback["coverage"] = {
            "score": coverage_score,
            "explanation": f"Coverage: {coverage_score:.3f}"
        }
        
        # Conciseness
        conciseness_score = self._evaluate_conciseness(source_text, summary)
        scores["conciseness"] = conciseness_score
        feedback["conciseness"] = {
            "score": conciseness_score,
            "explanation": f"Conciseness: {conciseness_score:.3f}"
        }
        
        # Coherence
        coherence_score = self._evaluate_coherence(summary)
        scores["coherence"] = coherence_score
        feedback["coherence"] = {
            "score": coherence_score,
            "explanation": f"Coherence: {coherence_score:.3f}"
        }
        
        # Accuracy
        accuracy_score = self._evaluate_accuracy(source_text, summary)
        scores["accuracy"] = accuracy_score
        feedback["accuracy"] = {
            "score": accuracy_score,
            "explanation": f"Accuracy: {accuracy_score:.3f}"
        }
        
        # Redundancy
        redundancy_score = self._evaluate_redundancy(summary)
        scores["redundancy"] = redundancy_score
        feedback["redundancy"] = {
            "score": redundancy_score,
            "explanation": f"Redundancy: {redundancy_score:.3f}"
        }
        
        # Calculate weighted composite score
        composite_score = sum(
            scores[criterion] * self.config.weights[criterion]
            for criterion in scores
        )
        
        # Generate overall feedback
        overall_feedback = {
            "domain": "summarization",
            "composite_score": composite_score,
            "criterion_scores": scores,
            "detailed_feedback": feedback,
            "summary_components": summary_components,
            "performance_level": self._get_performance_level(composite_score)
        }
        
        return composite_score, overall_feedback
    
    def _extract_summary_components(self, summary: str, source_text: str) -> Dict[str, Any]:
        """Extract components from the summary"""
        return {
            "summary_length": len(summary),
            "source_length": len(source_text),
            "compression_ratio": len(summary) / len(source_text) if source_text else 0,
            "sentence_count": len(summary.split('.')),
            "word_count": len(summary.split()),
            "has_introduction": bool(re.search(r'\b(introduction|overview|summary)\b', summary, re.IGNORECASE)),
            "has_conclusion": bool(re.search(r'\b(conclusion|in summary|overall)\b', summary, re.IGNORECASE))
        }
    
    def _evaluate_coverage(self, source_text: str, summary: str) -> float:
        """Evaluate how well the summary covers the main points"""
        
        # Extract key phrases from source text
        source_phrases = self._extract_key_phrases(source_text)
        summary_phrases = self._extract_key_phrases(summary)
        
        if not source_phrases:
            return 0.5
        
        # Calculate coverage
        covered_phrases = len(source_phrases.intersection(summary_phrases))
        coverage_score = covered_phrases / len(source_phrases)
        
        return min(1.0, coverage_score)
    
    def _extract_key_phrases(self, text: str) -> set:
        """Extract key phrases from text"""
        # Simple key phrase extraction
        words = re.findall(r'\b\w+\b', text.lower())
        
        # Filter out common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'}
        
        key_words = [word for word in words if word not in stop_words and len(word) > 3]
        
        # Create bigrams
        bigrams = [f"{key_words[i]} {key_words[i+1]}" for i in range(len(key_words)-1)]
        
        return set(key_words + bigrams)
    
    def _evaluate_conciseness(self, source_text: str, summary: str) -> float:
        """Evaluate how concise the summary is"""
        
        source_length = len(source_text.split())
        summary_length = len(summary.split())
        
        if source_length == 0:
            return 0.5
        
        # Ideal compression ratio is around 0.1-0.3
        compression_ratio = summary_length / source_length
        
        if 0.1 <= compression_ratio <= 0.3:
            conciseness_score = 1.0
        elif 0.05 <= compression_ratio <= 0.5:
            conciseness_score = 0.7
        elif 0.02 <= compression_ratio <= 0.7:
            conciseness_score = 0.5
        else:
            conciseness_score = 0.3
        
        return conciseness_score
    
    def _evaluate_coherence(self, summary: str) -> float:
        """Evaluate the coherence of the summary"""
        
        sentences = summary.split('.')
        if len(sentences) < 2:
            return 0.5
        
        # Check for logical connectors
        connectors = re.findall(r'\b(however|therefore|moreover|furthermore|additionally|first|second|third|next|then|finally)\b', summary, re.IGNORECASE)
        coherence_score = min(1.0, 0.5 + 0.1 * len(connectors))
        
        # Check for sentence length variation
        sentence_lengths = [len(s.split()) for s in sentences if s.strip()]
        if sentence_lengths:
            length_variation = max(sentence_lengths) - min(sentence_lengths)
            if length_variation > 5:  # Good variation
                coherence_score = min(1.0, coherence_score + 0.2)
        
        return min(1.0, coherence_score)
    
    def _evaluate_accuracy(self, source_text: str, summary: str) -> float:
        """Evaluate the accuracy of the summary"""
        
        # Simple accuracy check based on word overlap
        source_words = set(re.findall(r'\b\w+\b', source_text.lower()))
        summary_words = set(re.findall(r'\b\w+\b', summary.lower()))
        
        if not source_words:
            return 0.5
        
        # Calculate word overlap
        overlap = len(source_words.intersection(summary_words))
        accuracy_score = overlap / len(source_words)
        
        # Check for contradictory information (simple heuristic)
        contradiction_indicators = re.findall(r'\b(not|never|no|none|nothing)\b', summary, re.IGNORECASE)
        if contradiction_indicators:
            accuracy_score = max(0.0, accuracy_score - 0.1 * min(len(contradiction_indicators), 3))
        
        return min(1.0, accuracy_score)
    
    def _evaluate_redundancy(self, summary: str) -> float:
        """Evaluate redundancy in the summary"""
        
        sentences = summary.split('.')
        if len(sentences) < 2:
            return 1.0
        
        # Check for repeated phrases
        words = summary.lower().split()
        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        # Calculate redundancy score
        total_words = len(words)
        unique_words = len(word_counts)
        redundancy_score = unique_words / total_words if total_words > 0 else 1.0
        
        # Check for repeated sentence structures
        sentence_structures = []
        for sentence in sentences:
            if sentence.strip():
                structure = re.sub(r'\b\w+\b', 'WORD', sentence.strip())
                sentence_structures.append(structure)
        
        if len(sentence_structures) > 1:
            unique_structures = len(set(sentence_structures))
            structure_redundancy = unique_structures / len(sentence_structures)
            redundancy_score = (redundancy_score + structure_redundancy) / 2
        
        return min(1.0, redundancy_score)
    
    def _get_performance_level(self, score: float) -> str:
        """Get performance level based on score"""
        if score >= self.config.thresholds["excellent"]:
            return "excellent"
        elif score >= self.config.thresholds["good"]:
            return "good"
        elif score >= self.config.thresholds["fair"]:
            return "fair"
        else:
            return "poor"

class ReasoningEvaluator:
    """Evaluator for reasoning tasks"""
    
    def __init__(self, config: DomainConfig = None):
        self.config = config or self._get_default_config()
        self.logger = logging.getLogger("ReasoningEvaluator")
    
    def _get_default_config(self) -> DomainConfig:
        """Get default configuration for reasoning evaluation"""
        return DomainConfig(
            domain="reasoning",
            evaluation_criteria={
                "logical_structure": "Is the reasoning logically structured?",
                "step_by_step": "Does the response show clear step-by-step reasoning?",
                "assumptions": "Are assumptions clearly stated and justified?",
                "conclusions": "Are conclusions logically derived from premises?",
                "alternative_views": "Does the response consider alternative viewpoints?"
            },
            weights={
                "logical_structure": 0.25,
                "step_by_step": 0.25,
                "assumptions": 0.20,
                "conclusions": 0.20,
                "alternative_views": 0.10
            },
            thresholds={
                "excellent": 0.8,
                "good": 0.6,
                "fair": 0.4,
                "poor": 0.2
            }
        )
    
    def evaluate(self, prompt: str, response: str, 
                metadata: Dict[str, Any] = None) -> Tuple[float, Dict[str, Any]]:
        """Evaluate a reasoning response"""
        
        # Extract reasoning components
        reasoning_components = self._extract_reasoning_components(response)
        
        # Evaluate each criterion
        scores = {}
        feedback = {}
        
        # Logical structure
        structure_score = self._evaluate_logical_structure(response)
        scores["logical_structure"] = structure_score
        feedback["logical_structure"] = {
            "score": structure_score,
            "explanation": f"Logical structure: {structure_score:.3f}"
        }
        
        # Step-by-step reasoning
        step_score = self._evaluate_step_by_step(response)
        scores["step_by_step"] = step_score
        feedback["step_by_step"] = {
            "score": step_score,
            "explanation": f"Step-by-step reasoning: {step_score:.3f}"
        }
        
        # Assumptions
        assumptions_score = self._evaluate_assumptions(response)
        scores["assumptions"] = assumptions_score
        feedback["assumptions"] = {
            "score": assumptions_score,
            "explanation": f"Assumptions handling: {assumptions_score:.3f}"
        }
        
        # Conclusions
        conclusions_score = self._evaluate_conclusions(response)
        scores["conclusions"] = conclusions_score
        feedback["conclusions"] = {
            "score": conclusions_score,
            "explanation": f"Conclusions: {conclusions_score:.3f}"
        }
        
        # Alternative views
        alternatives_score = self._evaluate_alternative_views(response)
        scores["alternative_views"] = alternatives_score
        feedback["alternative_views"] = {
            "score": alternatives_score,
            "explanation": f"Alternative views: {alternatives_score:.3f}"
        }
        
        # Calculate weighted composite score
        composite_score = sum(
            scores[criterion] * self.config.weights[criterion]
            for criterion in scores
        )
        
        # Generate overall feedback
        overall_feedback = {
            "domain": "reasoning",
            "composite_score": composite_score,
            "criterion_scores": scores,
            "detailed_feedback": feedback,
            "reasoning_components": reasoning_components,
            "performance_level": self._get_performance_level(composite_score)
        }
        
        return composite_score, overall_feedback
    
    def _extract_reasoning_components(self, response: str) -> Dict[str, Any]:
        """Extract components from the reasoning response"""
        return {
            "length": len(response),
            "sentences": len(response.split('.')),
            "has_premises": bool(re.search(r'\b(premise|assumption|given|since|because)\b', response, re.IGNORECASE)),
            "has_conclusions": bool(re.search(r'\b(conclusion|therefore|thus|hence|so)\b', response, re.IGNORECASE)),
            "has_steps": bool(re.search(r'\b(step|first|second|third|next|then)\b', response, re.IGNORECASE)),
            "has_alternatives": bool(re.search(r'\b(however|alternatively|on the other hand|but|although)\b', response, re.IGNORECASE))
        }
    
    def _evaluate_logical_structure(self, response: str) -> float:
        """Evaluate the logical structure of the response"""
        
        # Check for logical connectors
        connectors = re.findall(r'\b(therefore|thus|hence|so|because|since|if|then|however|but|although)\b', response, re.IGNORECASE)
        
        # Check for clear structure indicators
        structure_indicators = re.findall(r'\b(first|second|third|next|then|finally|in conclusion|to summarize)\b', response, re.IGNORECASE)
        
        # Calculate structure score
        structure_score = 0.3  # Base score
        
        if connectors:
            structure_score += 0.3 * min(len(connectors), 3)
        
        if structure_indicators:
            structure_score += 0.4 * min(len(structure_indicators), 3)
        
        return min(1.0, structure_score)
    
    def _evaluate_step_by_step(self, response: str) -> float:
        """Evaluate step-by-step reasoning"""
        
        # Check for step indicators
        step_indicators = re.findall(r'\b(step|first|second|third|next|then|finally|initially|subsequently)\b', response, re.IGNORECASE)
        
        # Check for numbered steps
        numbered_steps = re.findall(r'\b\d+\.\s*\w+', response)
        
        # Calculate step score
        step_score = 0.2  # Base score
        
        if step_indicators:
            step_score += 0.4 * min(len(step_indicators), 4)
        
        if numbered_steps:
            step_score += 0.4 * min(len(numbered_steps), 4)
        
        return min(1.0, step_score)
    
    def _evaluate_assumptions(self, response: str) -> float:
        """Evaluate how assumptions are handled"""
        
        # Check for assumption indicators
        assumption_indicators = re.findall(r'\b(assume|assumption|given|premise|suppose|if we assume)\b', response, re.IGNORECASE)
        
        # Check for justification of assumptions
        justification_indicators = re.findall(r'\b(justified|reasonable|valid|supported by|based on)\b', response, re.IGNORECASE)
        
        # Calculate assumptions score
        assumptions_score = 0.3  # Base score
        
        if assumption_indicators:
            assumptions_score += 0.3 * min(len(assumption_indicators), 2)
        
        if justification_indicators:
            assumptions_score += 0.4 * min(len(justification_indicators), 2)
        
        return min(1.0, assumptions_score)
    
    def _evaluate_conclusions(self, response: str) -> float:
        """Evaluate the quality of conclusions"""
        
        # Check for conclusion indicators
        conclusion_indicators = re.findall(r'\b(conclusion|therefore|thus|hence|so|in summary|to conclude)\b', response, re.IGNORECASE)
        
        # Check for logical flow to conclusions
        logical_flow = re.findall(r'\b(because|since|given that|it follows that|this means)\b', response, re.IGNORECASE)
        
        # Calculate conclusions score
        conclusions_score = 0.3  # Base score
        
        if conclusion_indicators:
            conclusions_score += 0.4 * min(len(conclusion_indicators), 2)
        
        if logical_flow:
            conclusions_score += 0.3 * min(len(logical_flow), 2)
        
        return min(1.0, conclusions_score)
    
    def _evaluate_alternative_views(self, response: str) -> float:
        """Evaluate consideration of alternative viewpoints"""
        
        # Check for alternative indicators
        alternative_indicators = re.findall(r'\b(however|alternatively|on the other hand|but|although|while|despite|in contrast)\b', response, re.IGNORECASE)
        
        # Check for consideration of counterarguments
        counterargument_indicators = re.findall(r'\b(counterargument|objection|criticism|challenge|disagree)\b', response, re.IGNORECASE)
        
        # Calculate alternatives score
        alternatives_score = 0.2  # Base score
        
        if alternative_indicators:
            alternatives_score += 0.5 * min(len(alternative_indicators), 2)
        
        if counterargument_indicators:
            alternatives_score += 0.3 * min(len(counterargument_indicators), 2)
        
        return min(1.0, alternatives_score)
    
    def _get_performance_level(self, score: float) -> str:
        """Get performance level based on score"""
        if score >= self.config.thresholds["excellent"]:
            return "excellent"
        elif score >= self.config.thresholds["good"]:
            return "good"
        elif score >= self.config.thresholds["fair"]:
            return "fair"
        else:
            return "poor"

# Factory function for creating domain-specific evaluators
def create_domain_evaluator(domain: str, config: DomainConfig = None):
    """Create a domain-specific evaluator"""
    
    if domain == "qa":
        return QAEvaluator(config)
    elif domain == "summarization":
        return SummarizationEvaluator(config)
    elif domain == "reasoning":
        return ReasoningEvaluator(config)
    else:
        raise ValueError(f"Unsupported domain: {domain}")
