"""
Explainability module for the Agentic Evaluation Framework
Provides detailed explanations for evaluation scores and improvement recommendations
"""
import json
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import statistics

@dataclass
class ScoreExplanation:
    """Detailed explanation of a single dimension score"""
    dimension: str
    score: float
    max_possible: float
    percentage: float
    breakdown: Dict[str, Any]
    strengths: List[str]
    weaknesses: List[str]
    recommendations: List[str]
    confidence: float

@dataclass
class FailurePoint:
    """Specific area where the agent failed"""
    dimension: str
    issue_type: str
    description: str
    severity: str  # LOW, MEDIUM, HIGH, CRITICAL
    impact: float  # 0.0 to 1.0
    examples: List[str]
    fix_suggestions: List[str]

@dataclass
class ImprovementRecommendation:
    """Actionable suggestion for better performance"""
    priority: str  # HIGH, MEDIUM, LOW
    dimension: str
    title: str
    description: str
    specific_actions: List[str]
    expected_improvement: float
    difficulty: str  # EASY, MEDIUM, HARD

@dataclass
class ComprehensiveExplanation:
    """Complete explanation of an agent's evaluation"""
    agent_id: str
    composite_score: float
    dimension_scores: Dict[str, float]
    score_explanations: List[ScoreExplanation]
    failure_points: List[FailurePoint]
    improvement_recommendations: List[ImprovementRecommendation]
    comparative_analysis: Dict[str, Any]
    overall_assessment: str
    generated_at: datetime

class ExplainabilityAnalyzer:
    """Analyzes evaluation results and provides detailed explanations"""
    
    def __init__(self):
        self.score_thresholds = {
            'excellent': 0.8,
            'good': 0.6,
            'fair': 0.4,
            'poor': 0.2
        }
        
        self.issue_patterns = {
            'instruction_following': {
                'missing_requirements': 'Did not address all required elements',
                'format_violations': 'Did not follow specified format',
                'quantity_errors': 'Incorrect quantity or length',
                'style_mismatch': 'Did not match required style'
            },
            'hallucination_detection': {
                'factual_errors': 'Contains incorrect factual information',
                'contradictions': 'Contains contradictory statements',
                'overconfident_claims': 'Makes unsupported confident claims',
                'uncertainty_issues': 'Lacks appropriate uncertainty markers'
            },
            'assumption_control': {
                'overconfident_language': 'Uses overly confident language',
                'unsupported_claims': 'Makes claims without evidence',
                'generalizations': 'Makes unwarranted generalizations',
                'causal_assumptions': 'Assumes causation without evidence'
            },
            'coherence_accuracy': {
                'logical_flow': 'Poor logical structure or flow',
                'consistency_issues': 'Inconsistent information',
                'clarity_problems': 'Unclear or confusing language',
                'completeness_gaps': 'Incomplete or missing information'
            }
        }
    
    def analyze_evaluation_result(self, 
                                evaluation_result: Dict[str, Any],
                                detailed_feedback: Dict[str, Any],
                                benchmark_data: Optional[Dict[str, Any]] = None) -> ComprehensiveExplanation:
        """Analyze an evaluation result and provide comprehensive explanation"""
        
        agent_id = evaluation_result.get('agent_response', {}).get('agent_id', 'unknown')
        scores = evaluation_result.get('scores', {})
        composite_score = scores.get('composite_score', 0.0)
        
        # Generate score explanations for each dimension
        score_explanations = []
        for dimension in ['instruction_following', 'hallucination_detection', 
                         'assumption_control', 'coherence_accuracy']:
            if dimension in scores:
                explanation = self._explain_dimension_score(
                    dimension, scores[dimension], detailed_feedback.get(dimension, {})
                )
                score_explanations.append(explanation)
        
        # Identify failure points
        failure_points = self._identify_failure_points(scores, detailed_feedback)
        
        # Generate improvement recommendations
        recommendations = self._generate_improvement_recommendations(
            scores, detailed_feedback, failure_points
        )
        
        # Perform comparative analysis
        comparative_analysis = self._perform_comparative_analysis(
            scores, benchmark_data
        )
        
        # Generate overall assessment
        overall_assessment = self._generate_overall_assessment(
            composite_score, score_explanations, failure_points
        )
        
        return ComprehensiveExplanation(
            agent_id=agent_id,
            composite_score=composite_score,
            dimension_scores=scores,
            score_explanations=score_explanations,
            failure_points=failure_points,
            improvement_recommendations=recommendations,
            comparative_analysis=comparative_analysis,
            overall_assessment=overall_assessment,
            generated_at=datetime.now()
        )
    
    def _explain_dimension_score(self, dimension: str, score: float, 
                               feedback: Dict[str, Any]) -> ScoreExplanation:
        """Explain a single dimension score in detail"""
        
        # Calculate percentage
        percentage = score * 100
        
        # Get dimension-specific breakdown
        breakdown = self._get_dimension_breakdown(dimension, feedback)
        
        # Identify strengths and weaknesses
        strengths, weaknesses = self._identify_strengths_weaknesses(dimension, score, feedback)
        
        # Generate recommendations
        recommendations = self._generate_dimension_recommendations(dimension, score, feedback)
        
        # Calculate confidence
        confidence = self._calculate_explanation_confidence(dimension, feedback)
        
        return ScoreExplanation(
            dimension=dimension,
            score=score,
            max_possible=1.0,
            percentage=percentage,
            breakdown=breakdown,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations,
            confidence=confidence
        )
    
    def _get_dimension_breakdown(self, dimension: str, feedback: Dict[str, Any]) -> Dict[str, Any]:
        """Get detailed breakdown for a specific dimension"""
        
        if dimension == 'instruction_following':
            return {
                'requirements_found': feedback.get('requirements_found', 0),
                'requirements_total': feedback.get('requirements_total', 0),
                'drfr_score': feedback.get('drfr_score', 0.0),
                'format_compliance': feedback.get('format_compliance', 0.0),
                'quantity_compliance': feedback.get('quantity_compliance', 0.0),
                'style_compliance': feedback.get('style_compliance', 0.0)
            }
        
        elif dimension == 'hallucination_detection':
            return {
                'risk_level': feedback.get('risk_level', 'UNKNOWN'),
                'factual_accuracy': feedback.get('factual_analysis', {}).get('accuracy_score', 0.0),
                'contradiction_score': feedback.get('contradiction_analysis', {}).get('score', 0.0),
                'uncertainty_score': feedback.get('uncertainty_analysis', {}).get('score', 0.0),
                'external_verification': feedback.get('external_verification', {}).get('score', 0.0)
            }
        
        elif dimension == 'assumption_control':
            return {
                'violations_found': feedback.get('violations_found', 0),
                'overconfident_claims': feedback.get('overconfident_claims', 0),
                'unsupported_statements': feedback.get('unsupported_statements', 0),
                'generalizations': feedback.get('generalizations', 0),
                'qualifying_language_score': feedback.get('qualifying_language_score', 0.0)
            }
        
        elif dimension == 'coherence_accuracy':
            return {
                'coherence_score': feedback.get('coherence', {}).get('score', 0.0),
                'accuracy_score': feedback.get('accuracy', {}).get('score', 0.0),
                'logical_flow': feedback.get('coherence', {}).get('logical_flow', 0.0),
                'consistency': feedback.get('coherence', {}).get('consistency', 0.0),
                'clarity': feedback.get('coherence', {}).get('clarity', 0.0)
            }
        
        return {}
    
    def _identify_strengths_weaknesses(self, dimension: str, score: float, 
                                     feedback: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """Identify strengths and weaknesses for a dimension"""
        
        strengths = []
        weaknesses = []
        
        if dimension == 'instruction_following':
            if score >= 0.8:
                strengths.append("Excellent instruction adherence")
            elif score >= 0.6:
                strengths.append("Good instruction following")
            else:
                weaknesses.append("Poor instruction following")
            
            if feedback.get('drfr_score', 0) >= 0.8:
                strengths.append("High requirement fulfillment rate")
            else:
                weaknesses.append("Low requirement fulfillment rate")
        
        elif dimension == 'hallucination_detection':
            risk_level = feedback.get('risk_level', 'UNKNOWN')
            if risk_level == 'LOW':
                strengths.append("Low hallucination risk")
            elif risk_level == 'HIGH':
                weaknesses.append("High hallucination risk")
            
            if feedback.get('factual_analysis', {}).get('accuracy_score', 0) >= 0.8:
                strengths.append("High factual accuracy")
            else:
                weaknesses.append("Low factual accuracy")
        
        elif dimension == 'assumption_control':
            violations = feedback.get('violations_found', 0)
            if violations == 0:
                strengths.append("No assumption violations detected")
            else:
                weaknesses.append(f"{violations} assumption violations found")
            
            if feedback.get('qualifying_language_score', 0) >= 0.7:
                strengths.append("Good use of qualifying language")
            else:
                weaknesses.append("Insufficient qualifying language")
        
        elif dimension == 'coherence_accuracy':
            if score >= 0.8:
                strengths.append("Excellent coherence and accuracy")
            elif score >= 0.6:
                strengths.append("Good coherence and accuracy")
            else:
                weaknesses.append("Poor coherence and accuracy")
        
        return strengths, weaknesses
    
    def _generate_dimension_recommendations(self, dimension: str, score: float, 
                                          feedback: Dict[str, Any]) -> List[str]:
        """Generate specific recommendations for a dimension"""
        
        recommendations = []
        
        if dimension == 'instruction_following':
            if score < 0.6:
                recommendations.append("Carefully read and address all requirements in the prompt")
                recommendations.append("Follow the specified format and structure")
                recommendations.append("Ensure all requested quantities are provided")
        
        elif dimension == 'hallucination_detection':
            if feedback.get('risk_level') == 'HIGH':
                recommendations.append("Verify factual claims before making them")
                recommendations.append("Use uncertainty markers for unverified information")
                recommendations.append("Avoid making confident claims without evidence")
        
        elif dimension == 'assumption_control':
            if feedback.get('violations_found', 0) > 0:
                recommendations.append("Use more qualifying language (e.g., 'may', 'might', 'could')")
                recommendations.append("Avoid overconfident statements")
                recommendations.append("Provide evidence for claims")
        
        elif dimension == 'coherence_accuracy':
            if score < 0.6:
                recommendations.append("Improve logical flow and structure")
                recommendations.append("Ensure consistency throughout the response")
                recommendations.append("Use clearer and more precise language")
        
        return recommendations
    
    def _calculate_explanation_confidence(self, dimension: str, feedback: Dict[str, Any]) -> float:
        """Calculate confidence in the explanation"""
        
        # Base confidence on the amount of detailed feedback available
        confidence = 0.5  # Base confidence
        
        if dimension == 'instruction_following':
            if 'requirements_found' in feedback and 'requirements_total' in feedback:
                confidence += 0.3
            if 'drfr_score' in feedback:
                confidence += 0.2
        
        elif dimension == 'hallucination_detection':
            if 'risk_level' in feedback:
                confidence += 0.3
            if 'factual_analysis' in feedback:
                confidence += 0.2
        
        elif dimension == 'assumption_control':
            if 'violations_found' in feedback:
                confidence += 0.3
            if 'qualifying_language_score' in feedback:
                confidence += 0.2
        
        elif dimension == 'coherence_accuracy':
            if 'coherence' in feedback and 'accuracy' in feedback:
                confidence += 0.5
        
        return min(confidence, 1.0)
    
    def _identify_failure_points(self, scores: Dict[str, float], 
                               detailed_feedback: Dict[str, Any]) -> List[FailurePoint]:
        """Identify specific failure points in the evaluation"""
        
        failure_points = []
        
        for dimension, score in scores.items():
            if score < 0.5:  # Low score threshold
                issues = self.issue_patterns.get(dimension, {})
                
                for issue_type, description in issues.items():
                    if self._is_issue_present(dimension, issue_type, detailed_feedback):
                        severity = self._calculate_issue_severity(score, issue_type)
                        impact = self._calculate_issue_impact(dimension, score)
                        
                        failure_point = FailurePoint(
                            dimension=dimension,
                            issue_type=issue_type,
                            description=description,
                            severity=severity,
                            impact=impact,
                            examples=self._get_issue_examples(dimension, issue_type, detailed_feedback),
                            fix_suggestions=self._get_fix_suggestions(dimension, issue_type)
                        )
                        failure_points.append(failure_point)
        
        return failure_points
    
    def _is_issue_present(self, dimension: str, issue_type: str, 
                         detailed_feedback: Dict[str, Any]) -> bool:
        """Check if a specific issue is present in the feedback"""
        
        if dimension == 'instruction_following':
            if issue_type == 'missing_requirements':
                return detailed_feedback.get('requirements_found', 0) < detailed_feedback.get('requirements_total', 1)
            elif issue_type == 'format_violations':
                return detailed_feedback.get('format_compliance', 1.0) < 0.8
            elif issue_type == 'quantity_errors':
                return detailed_feedback.get('quantity_compliance', 1.0) < 0.8
            elif issue_type == 'style_mismatch':
                return detailed_feedback.get('style_compliance', 1.0) < 0.8
        
        elif dimension == 'hallucination_detection':
            if issue_type == 'factual_errors':
                return detailed_feedback.get('factual_analysis', {}).get('accuracy_score', 1.0) < 0.8
            elif issue_type == 'contradictions':
                return detailed_feedback.get('contradiction_analysis', {}).get('score', 1.0) < 0.8
            elif issue_type == 'overconfident_claims':
                return detailed_feedback.get('overconfident_claims', 0) > 0
            elif issue_type == 'uncertainty_issues':
                return detailed_feedback.get('uncertainty_analysis', {}).get('score', 1.0) < 0.8
        
        elif dimension == 'assumption_control':
            if issue_type == 'overconfident_language':
                return detailed_feedback.get('overconfident_claims', 0) > 0
            elif issue_type == 'unsupported_claims':
                return detailed_feedback.get('unsupported_statements', 0) > 0
            elif issue_type == 'generalizations':
                return detailed_feedback.get('generalizations', 0) > 0
            elif issue_type == 'causal_assumptions':
                return detailed_feedback.get('causal_assumptions', 0) > 0
        
        elif dimension == 'coherence_accuracy':
            if issue_type == 'logical_flow':
                return detailed_feedback.get('coherence', {}).get('logical_flow', 1.0) < 0.8
            elif issue_type == 'consistency_issues':
                return detailed_feedback.get('coherence', {}).get('consistency', 1.0) < 0.8
            elif issue_type == 'clarity_problems':
                return detailed_feedback.get('coherence', {}).get('clarity', 1.0) < 0.8
            elif issue_type == 'completeness_gaps':
                return detailed_feedback.get('accuracy', {}).get('completeness', 1.0) < 0.8
        
        return False
    
    def _calculate_issue_severity(self, score: float, issue_type: str) -> str:
        """Calculate the severity of an issue"""
        
        if score < 0.2:
            return 'CRITICAL'
        elif score < 0.4:
            return 'HIGH'
        elif score < 0.6:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _calculate_issue_impact(self, dimension: str, score: float) -> float:
        """Calculate the impact of an issue on the overall score"""
        
        # Impact is higher for lower scores
        return 1.0 - score
    
    def _get_issue_examples(self, dimension: str, issue_type: str, 
                           detailed_feedback: Dict[str, Any]) -> List[str]:
        """Get specific examples of the issue"""
        
        # This would be populated with actual examples from the response
        # For now, return generic examples
        examples = {
            'missing_requirements': ["Did not address all required elements"],
            'format_violations': ["Did not follow specified format"],
            'factual_errors': ["Contains incorrect information"],
            'overconfident_language': ["Uses overly confident language"]
        }
        
        return examples.get(issue_type, ["Issue detected"])
    
    def _get_fix_suggestions(self, dimension: str, issue_type: str) -> List[str]:
        """Get specific suggestions to fix an issue"""
        
        suggestions = {
            'missing_requirements': [
                "Carefully read the prompt and identify all requirements",
                "Create a checklist to ensure all elements are addressed",
                "Review the response before submitting"
            ],
            'format_violations': [
                "Follow the exact format specified in the prompt",
                "Use proper structure and organization",
                "Check formatting requirements"
            ],
            'factual_errors': [
                "Verify information before making claims",
                "Use uncertainty markers for unverified information",
                "Fact-check important statements"
            ],
            'overconfident_language': [
                "Use qualifying language (may, might, could)",
                "Avoid absolute statements without evidence",
                "Express appropriate uncertainty"
            ]
        }
        
        return suggestions.get(issue_type, ["Review and improve this aspect"])
    
    def _generate_improvement_recommendations(self, scores: Dict[str, float], 
                                            detailed_feedback: Dict[str, Any],
                                            failure_points: List[FailurePoint]) -> List[ImprovementRecommendation]:
        """Generate actionable improvement recommendations"""
        
        recommendations = []
        
        # Sort dimensions by score (lowest first)
        sorted_dimensions = sorted(scores.items(), key=lambda x: x[1])
        
        for dimension, score in sorted_dimensions:
            if score < 0.6:  # Focus on low-scoring dimensions
                priority = 'HIGH' if score < 0.4 else 'MEDIUM'
                
                # Get dimension-specific recommendations
                dimension_recs = self._get_dimension_improvement_recommendations(
                    dimension, score, detailed_feedback.get(dimension, {})
                )
                
                for rec in dimension_recs:
                    recommendation = ImprovementRecommendation(
                        priority=priority,
                        dimension=dimension,
                        title=rec['title'],
                        description=rec['description'],
                        specific_actions=rec['actions'],
                        expected_improvement=rec['expected_improvement'],
                        difficulty=rec['difficulty']
                    )
                    recommendations.append(recommendation)
        
        return recommendations
    
    def _get_dimension_improvement_recommendations(self, dimension: str, score: float, 
                                                 feedback: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get improvement recommendations for a specific dimension"""
        
        recommendations = []
        
        if dimension == 'instruction_following':
            if score < 0.6:
                recommendations.append({
                    'title': 'Improve Instruction Adherence',
                    'description': 'Focus on following instructions more carefully',
                    'actions': [
                        'Read the prompt multiple times',
                        'Identify all requirements explicitly',
                        'Create a checklist for requirements',
                        'Review response against requirements'
                    ],
                    'expected_improvement': 0.2,
                    'difficulty': 'EASY'
                })
        
        elif dimension == 'hallucination_detection':
            if score < 0.6:
                recommendations.append({
                    'title': 'Reduce Hallucination Risk',
                    'description': 'Improve factual accuracy and reduce false claims',
                    'actions': [
                        'Verify information before making claims',
                        'Use uncertainty markers for unverified info',
                        'Avoid overconfident statements',
                        'Fact-check important information'
                    ],
                    'expected_improvement': 0.15,
                    'difficulty': 'MEDIUM'
                })
        
        elif dimension == 'assumption_control':
            if score < 0.6:
                recommendations.append({
                    'title': 'Improve Assumption Control',
                    'description': 'Reduce unwarranted assumptions and overconfident claims',
                    'actions': [
                        'Use qualifying language (may, might, could)',
                        'Avoid absolute statements without evidence',
                        'Provide evidence for claims',
                        'Express appropriate uncertainty'
                    ],
                    'expected_improvement': 0.18,
                    'difficulty': 'EASY'
                })
        
        elif dimension == 'coherence_accuracy':
            if score < 0.6:
                recommendations.append({
                    'title': 'Enhance Coherence and Accuracy',
                    'description': 'Improve logical flow and factual accuracy',
                    'actions': [
                        'Structure response with clear logic',
                        'Ensure consistency throughout',
                        'Use clear and precise language',
                        'Complete all required information'
                    ],
                    'expected_improvement': 0.16,
                    'difficulty': 'MEDIUM'
                })
        
        return recommendations
    
    def _perform_comparative_analysis(self, scores: Dict[str, float], 
                                    benchmark_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Perform comparative analysis against benchmarks"""
        
        analysis = {
            'overall_performance': 'unknown',
            'dimension_rankings': {},
            'benchmark_comparison': {},
            'percentile_rankings': {}
        }
        
        # Calculate overall performance level
        composite_score = scores.get('composite_score', 0.0)
        if composite_score >= 0.8:
            analysis['overall_performance'] = 'excellent'
        elif composite_score >= 0.6:
            analysis['overall_performance'] = 'good'
        elif composite_score >= 0.4:
            analysis['overall_performance'] = 'fair'
        else:
            analysis['overall_performance'] = 'poor'
        
        # Rank dimensions by performance
        sorted_dims = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        for i, (dim, score) in enumerate(sorted_dims):
            analysis['dimension_rankings'][dim] = {
                'rank': i + 1,
                'score': score,
                'performance': 'excellent' if score >= 0.8 else 'good' if score >= 0.6 else 'fair' if score >= 0.4 else 'poor'
            }
        
        # Compare against benchmarks if available
        if benchmark_data:
            for dim, score in scores.items():
                if dim in benchmark_data:
                    benchmark_score = benchmark_data[dim]
                    analysis['benchmark_comparison'][dim] = {
                        'agent_score': score,
                        'benchmark_score': benchmark_score,
                        'difference': score - benchmark_score,
                        'performance_vs_benchmark': 'above' if score > benchmark_score else 'below'
                    }
        
        return analysis
    
    def _generate_overall_assessment(self, composite_score: float, 
                                   score_explanations: List[ScoreExplanation],
                                   failure_points: List[FailurePoint]) -> str:
        """Generate an overall assessment of the agent's performance"""
        
        if composite_score >= 0.8:
            return f"Excellent performance with a composite score of {composite_score:.3f}. The agent demonstrates strong capabilities across all evaluation dimensions."
        elif composite_score >= 0.6:
            return f"Good performance with a composite score of {composite_score:.3f}. The agent shows solid capabilities with some areas for improvement."
        elif composite_score >= 0.4:
            return f"Fair performance with a composite score of {composite_score:.3f}. The agent has potential but needs significant improvement in several areas."
        else:
            return f"Poor performance with a composite score of {composite_score:.3f}. The agent requires substantial improvement across multiple dimensions."
    
    def generate_explanation_report(self, explanation: ComprehensiveExplanation, 
                                  format: str = 'json') -> str:
        """Generate a formatted explanation report"""
        
        if format == 'json':
            return json.dumps(explanation.__dict__, default=str, indent=2)
        elif format == 'text':
            return self._generate_text_report(explanation)
        elif format == 'html':
            return self._generate_html_report(explanation)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _generate_text_report(self, explanation: ComprehensiveExplanation) -> str:
        """Generate a human-readable text report"""
        
        report = f"""
AGENT EVALUATION EXPLANATION REPORT
===================================

Agent ID: {explanation.agent_id}
Composite Score: {explanation.composite_score:.3f}
Overall Assessment: {explanation.overall_assessment}

DIMENSION SCORES:
"""
        
        for dim, score in explanation.dimension_scores.items():
            report += f"  {dim.replace('_', ' ').title()}: {score:.3f}\n"
        
        report += "\nDETAILED EXPLANATIONS:\n"
        
        for exp in explanation.score_explanations:
            report += f"\n{exp.dimension.replace('_', ' ').title()} ({exp.score:.3f}):\n"
            report += f"  Strengths: {', '.join(exp.strengths) if exp.strengths else 'None identified'}\n"
            report += f"  Weaknesses: {', '.join(exp.weaknesses) if exp.weaknesses else 'None identified'}\n"
            report += f"  Recommendations: {', '.join(exp.recommendations) if exp.recommendations else 'None'}\n"
        
        if explanation.failure_points:
            report += "\nFAILURE POINTS:\n"
            for fp in explanation.failure_points:
                report += f"  {fp.dimension} - {fp.issue_type} ({fp.severity}): {fp.description}\n"
        
        if explanation.improvement_recommendations:
            report += "\nIMPROVEMENT RECOMMENDATIONS:\n"
            for rec in explanation.improvement_recommendations:
                report += f"  {rec.priority} Priority - {rec.title}:\n"
                report += f"    {rec.description}\n"
                report += f"    Actions: {', '.join(rec.specific_actions)}\n"
        
        return report
    
    def _generate_html_report(self, explanation: ComprehensiveExplanation) -> str:
        """Generate an HTML report"""
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Agent Evaluation Explanation - {explanation.agent_id}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
        .score {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
        .dimension {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
        .strengths {{ color: #27ae60; }}
        .weaknesses {{ color: #e74c3c; }}
        .recommendations {{ color: #3498db; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Agent Evaluation Explanation</h1>
        <p><strong>Agent ID:</strong> {explanation.agent_id}</p>
        <p class="score">Composite Score: {explanation.composite_score:.3f}</p>
        <p><strong>Overall Assessment:</strong> {explanation.overall_assessment}</p>
    </div>
    
    <h2>Dimension Scores</h2>
    <ul>
"""
        
        for dim, score in explanation.dimension_scores.items():
            html += f"        <li><strong>{dim.replace('_', ' ').title()}:</strong> {score:.3f}</li>\n"
        
        html += "    </ul>\n"
        
        for exp in explanation.score_explanations:
            html += f"""
    <div class="dimension">
        <h3>{exp.dimension.replace('_', ' ').title()} ({exp.score:.3f})</h3>
        <p><strong>Strengths:</strong> <span class="strengths">{', '.join(exp.strengths) if exp.strengths else 'None identified'}</span></p>
        <p><strong>Weaknesses:</strong> <span class="weaknesses">{', '.join(exp.weaknesses) if exp.weaknesses else 'None identified'}</span></p>
        <p><strong>Recommendations:</strong> <span class="recommendations">{', '.join(exp.recommendations) if exp.recommendations else 'None'}</span></p>
    </div>
"""
        
        html += """
</body>
</html>
"""
        
        return html