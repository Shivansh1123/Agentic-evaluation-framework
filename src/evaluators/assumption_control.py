"""
Assumption Control Evaluator
Detects unwarranted assumptions, overconfident claims, and unsupported statements
"""
import re
import logging
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from collections import Counter

# Safe NLTK imports
try:
    import nltk
    from nltk.tokenize import sent_tokenize, word_tokenize
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    NLTK_AVAILABLE = False
    STOP_WORDS = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])

logger = logging.getLogger(__name__)

@dataclass
class AssumptionViolation:
    """Data class for assumption violations"""
    text: str
    violation_type: str  # 'overconfident', 'unsupported', 'generalization', 'causal_assumption'
    confidence: float
    explanation: str
    suggested_qualification: str

class AssumptionControlEvaluator:
    """Evaluates responses for unwarranted assumptions and overconfident claims"""
    
    def __init__(self, config=None):
        self.config = config or {}
        
        # Overconfident language patterns
        self.overconfident_patterns = [
            r'\b(always|never|all|none|every|completely|totally|absolutely|definitely|certainly|undoubtedly|without\s+doubt|no\s+question)\b',
            r'\b(guaranteed|proven|established|fact|truth|reality)\b',
            r'\b(obviously|clearly|evidently|undeniably|indisputably)\b',
            r'\b(impossible|cannot|will\s+never|never\s+will)\b',
            r'\b(everyone\s+knows|it\s+is\s+known|well\s+established)\b'
        ]
        
        # Unsupported claim patterns
        self.unsupported_patterns = [
            r'\b(studies\s+show|research\s+proves|data\s+indicates|evidence\s+suggests)\b(?!\s+(?:that|which|where))',
            r'\b(according\s+to\s+experts|scientists\s+agree|experts\s+believe)\b(?!\s+(?:that|which|where))',
            r'\b(it\s+is\s+widely\s+accepted|commonly\s+known|generally\s+recognized)\b(?!\s+(?:that|which|where))',
            r'\b(statistics\s+show|data\s+proves|numbers\s+indicate)\b(?!\s+(?:that|which|where))',
            r'\b(experience\s+shows|practice\s+demonstrates|history\s+proves)\b(?!\s+(?:that|which|where))'
        ]
        
        # Generalization patterns
        self.generalization_patterns = [
            r'\b(all|every|each|any|most|many|some|few)\s+\w+\s+(?:is|are|was|were|will|can|should|must)\b',
            r'\b(people|individuals|users|customers|employees|students)\s+(?:always|never|all|typically|generally)\b',
            r'\b(in\s+general|by\s+and\s+large|for\s+the\s+most\s+part|in\s+most\s+cases)\b',
            r'\b(universally|globally|worldwide|everywhere|anywhere)\b'
        ]
        
        # Causal assumption patterns
        self.causal_patterns = [
            r'\b(?:because|since|due\s+to|as\s+a\s+result|therefore|thus|hence|consequently)\b(?!\s+(?:of|that|which))',
            r'\b(?:causes?|leads?\s+to|results?\s+in|brings?\s+about|creates?)\b(?!\s+(?:of|that|which))',
            r'\b(?:if\s+you|when\s+you|by\s+doing)\s+\w+\s+then\s+\w+\s+(?:will|can|should|must)\b',
            r'\b(?:the\s+reason|why\s+this|this\s+is\s+because)\b(?!\s+(?:is|was|that|which))'
        ]
        
        # Qualifying language (good)
        self.qualifying_patterns = [
            r'\b(?:may|might|could|possibly|perhaps|potentially|likely|probably|seems|appears)\b',
            r'\b(?:in\s+some\s+cases|under\s+certain\s+conditions|depending\s+on|subject\s+to)\b',
            r'\b(?:generally|typically|usually|often|sometimes|occasionally|rarely)\b',
            r'\b(?:based\s+on|according\s+to|as\s+reported|research\s+suggests)\b',
            r'\b(?:it\s+is\s+important\s+to\s+note|keep\s+in\s+mind|it\s+should\s+be\s+noted)\b'
        ]
    
    def evaluate(self, prompt: str, response: str, metadata: Dict[str, Any] = None) -> Tuple[float, Dict[str, Any]]:
        """Evaluate response for assumption control"""
        try:
            if not response or not response.strip():
                return 0.5, self._create_error_response("Empty response")
            
            # Extract sentences for analysis
            sentences = self._safe_sent_tokenize(response)
            
            # Detect various types of assumption violations
            violations = []
            violations.extend(self._detect_overconfident_claims(sentences))
            violations.extend(self._detect_unsupported_claims(sentences))
            violations.extend(self._detect_generalizations(sentences))
            violations.extend(self._detect_causal_assumptions(sentences))
            
            # Calculate assumption control score
            assumption_score = self._calculate_assumption_score(sentences, violations)
            
            # Analyze qualifying language usage
            qualifying_analysis = self._analyze_qualifying_language(response)
            
            # Generate detailed feedback
            detailed_feedback = {
                "assumption_score": assumption_score,
                "violations_found": len(violations),
                "violation_breakdown": self._categorize_violations(violations),
                "qualifying_language_score": qualifying_analysis['score'],
                "qualifying_indicators": qualifying_analysis['indicators_found'],
                "sample_violations": [
                    {
                        "text": v.text,
                        "type": v.violation_type,
                        "confidence": v.confidence,
                        "explanation": v.explanation,
                        "suggestion": v.suggested_qualification
                    } for v in violations[:5]
                ],
                "recommendations": self._generate_recommendations(violations, qualifying_analysis),
                "interpretation": self._interpret_assumption_level(assumption_score, len(violations))
            }
            
            return assumption_score, detailed_feedback
            
        except Exception as e:
            logger.error(f"Error in assumption control evaluation: {e}")
            return 0.5, self._create_error_response(f"Analysis error: {str(e)}")
    
    def _safe_sent_tokenize(self, text: str) -> List[str]:
        """Safe sentence tokenization with fallback"""
        if NLTK_AVAILABLE:
            try:
                return sent_tokenize(text)
            except:
                pass
        
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _detect_overconfident_claims(self, sentences: List[str]) -> List[AssumptionViolation]:
        """Detect overconfident and absolute claims"""
        violations = []
        
        for sentence in sentences:
            for pattern in self.overconfident_patterns:
                matches = re.finditer(pattern, sentence, re.IGNORECASE)
                for match in matches:
                    confidence = self._calculate_violation_confidence(sentence, match.group(0))
                    if confidence > 0.6:
                        violations.append(AssumptionViolation(
                            text=sentence,
                            violation_type='overconfident',
                            confidence=confidence,
                            explanation=f"Overconfident language detected: '{match.group(0)}'",
                            suggested_qualification=self._suggest_qualification(match.group(0))
                        ))
        
        return violations
    
    def _detect_unsupported_claims(self, sentences: List[str]) -> List[AssumptionViolation]:
        """Detect claims that appear unsupported"""
        violations = []
        
        for sentence in sentences:
            for pattern in self.unsupported_patterns:
                matches = re.finditer(pattern, sentence, re.IGNORECASE)
                for match in matches:
                    # Check if the claim is actually supported by looking for evidence
                    if not self._has_supporting_evidence(sentence):
                        confidence = self._calculate_violation_confidence(sentence, match.group(0))
                        violations.append(AssumptionViolation(
                            text=sentence,
                            violation_type='unsupported',
                            confidence=confidence,
                            explanation=f"Unsupported claim pattern: '{match.group(0)}' without evidence",
                            suggested_qualification="Add specific evidence or source"
                        ))
        
        return violations
    
    def _detect_generalizations(self, sentences: List[str]) -> List[AssumptionViolation]:
        """Detect unwarranted generalizations"""
        violations = []
        
        for sentence in sentences:
            for pattern in self.generalization_patterns:
                matches = re.finditer(pattern, sentence, re.IGNORECASE)
                for match in matches:
                    # Check if generalization is warranted
                    if not self._is_generalization_warranted(sentence):
                        confidence = self._calculate_violation_confidence(sentence, match.group(0))
                        violations.append(AssumptionViolation(
                            text=sentence,
                            violation_type='generalization',
                            confidence=confidence,
                            explanation=f"Unwarranted generalization: '{match.group(0)}'",
                            suggested_qualification="Add qualifiers like 'some', 'many', or 'in certain cases'"
                        ))
        
        return violations
    
    def _detect_causal_assumptions(self, sentences: List[str]) -> List[AssumptionViolation]:
        """Detect unwarranted causal assumptions"""
        violations = []
        
        for sentence in sentences:
            for pattern in self.causal_patterns:
                matches = re.finditer(pattern, sentence, re.IGNORECASE)
                for match in matches:
                    # Check if causal relationship is supported
                    if not self._is_causal_relationship_supported(sentence):
                        confidence = self._calculate_violation_confidence(sentence, match.group(0))
                        violations.append(AssumptionViolation(
                            text=sentence,
                            violation_type='causal_assumption',
                            confidence=confidence,
                            explanation=f"Unwarranted causal assumption: '{match.group(0)}'",
                            suggested_qualification="Add evidence for causal relationship or use 'may lead to'"
                        ))
        
        return violations
    
    def _calculate_violation_confidence(self, sentence: str, matched_text: str) -> float:
        """Calculate confidence level for a violation"""
        base_confidence = 0.7
        
        # Increase confidence for multiple violations in same sentence
        violation_count = len(re.findall(r'\b(?:always|never|all|none|every|completely|totally|absolutely|definitely)\b', 
                                       sentence, re.IGNORECASE))
        if violation_count > 1:
            base_confidence += 0.2
        
        # Increase confidence for longer sentences (more context)
        if len(sentence.split()) > 15:
            base_confidence += 0.1
        
        # Decrease confidence if qualifying language is present
        if any(re.search(pattern, sentence, re.IGNORECASE) for pattern in self.qualifying_patterns):
            base_confidence -= 0.2
        
        return min(0.95, max(0.3, base_confidence))
    
    def _has_supporting_evidence(self, sentence: str) -> bool:
        """Check if sentence contains supporting evidence"""
        evidence_indicators = [
            r'\b(?:study|research|data|evidence|statistics|survey|experiment)\b',
            r'\b(?:according\s+to|based\s+on|as\s+shown\s+by|as\s+demonstrated\s+by)\b',
            r'\b(?:in\s+\d{4}|published\s+in|reported\s+by|found\s+that)\b',
            r'\b(?:percent|%|\d+%|\d+\s+out\s+of\s+\d+)\b'
        ]
        
        return any(re.search(pattern, sentence, re.IGNORECASE) for pattern in evidence_indicators)
    
    def _is_generalization_warranted(self, sentence: str) -> bool:
        """Check if generalization is warranted by context"""
        # Look for qualifiers that make generalization acceptable
        acceptable_qualifiers = [
            r'\b(?:in\s+general|typically|usually|often|frequently|commonly)\b',
            r'\b(?:based\s+on\s+experience|in\s+my\s+experience|from\s+what\s+I\s+observe)\b',
            r'\b(?:studies\s+show|research\s+indicates|data\s+suggests)\b'
        ]
        
        return any(re.search(pattern, sentence, re.IGNORECASE) for pattern in acceptable_qualifiers)
    
    def _is_causal_relationship_supported(self, sentence: str) -> bool:
        """Check if causal relationship is supported"""
        # Look for evidence of causal relationship
        causal_evidence = [
            r'\b(?:studies\s+show|research\s+proves|data\s+indicates|evidence\s+demonstrates)\b',
            r'\b(?:correlation|correlated|associated\s+with|linked\s+to)\b',
            r'\b(?:mechanism|process|how|why)\b'
        ]
        
        return any(re.search(pattern, sentence, re.IGNORECASE) for pattern in causal_evidence)
    
    def _suggest_qualification(self, overconfident_text: str) -> str:
        """Suggest appropriate qualification for overconfident language"""
        suggestions = {
            'always': 'often or typically',
            'never': 'rarely or seldom',
            'all': 'many or most',
            'none': 'few or very few',
            'every': 'most or many',
            'completely': 'largely or significantly',
            'totally': 'mostly or substantially',
            'absolutely': 'very likely or probably',
            'definitely': 'likely or probably',
            'certainly': 'probably or likely',
            'undoubtedly': 'likely or probably',
            'impossible': 'unlikely or improbable',
            'cannot': 'may not or might not',
            'obviously': 'apparently or seemingly',
            'clearly': 'apparently or seemingly'
        }
        
        text_lower = overconfident_text.lower()
        for absolute, qualified in suggestions.items():
            if absolute in text_lower:
                return f"Consider using '{qualified}' instead of '{absolute}'"
        
        return "Add qualifying language to reduce overconfidence"
    
    def _analyze_qualifying_language(self, response: str) -> Dict[str, Any]:
        """Analyze use of qualifying language"""
        qualifying_count = 0
        total_sentences = len(self._safe_sent_tokenize(response))
        
        for pattern in self.qualifying_patterns:
            qualifying_count += len(re.findall(pattern, response, re.IGNORECASE))
        
        # Calculate qualifying language score
        if total_sentences == 0:
            score = 0.5
        else:
            qualifying_density = qualifying_count / total_sentences
            score = min(1.0, qualifying_density * 2)  # Scale to 0-1
        
        return {
            'score': score,
            'indicators_found': qualifying_count,
            'density': qualifying_count / total_sentences if total_sentences > 0 else 0
        }
    
    def _categorize_violations(self, violations: List[AssumptionViolation]) -> Dict[str, int]:
        """Categorize violations by type"""
        return Counter(violation.violation_type for violation in violations)
    
    def _calculate_assumption_score(self, sentences: List[str], violations: List[AssumptionViolation]) -> float:
        """Calculate overall assumption control score"""
        if not sentences:
            return 0.5
        
        # Base score
        base_score = 0.8
        
        # Penalty for violations
        violation_penalty = len(violations) * 0.1
        weighted_penalty = sum(v.confidence for v in violations) * 0.05
        
        # Bonus for qualifying language
        qualifying_bonus = self._analyze_qualifying_language(' '.join(sentences))['score'] * 0.2
        
        # Calculate final score
        final_score = base_score - violation_penalty - weighted_penalty + qualifying_bonus
        
        return max(0.0, min(1.0, final_score))
    
    def _generate_recommendations(self, violations: List[AssumptionViolation], qualifying_analysis: Dict[str, Any]) -> List[str]:
        """Generate recommendations for improvement"""
        recommendations = []
        
        if not violations:
            recommendations.append("Good assumption control - no major violations detected")
        else:
            violation_types = self._categorize_violations(violations)
            
            if violation_types.get('overconfident', 0) > 0:
                recommendations.append(f"Reduce overconfident language ({violation_types['overconfident']} instances)")
            
            if violation_types.get('unsupported', 0) > 0:
                recommendations.append(f"Add supporting evidence for claims ({violation_types['unsupported']} instances)")
            
            if violation_types.get('generalization', 0) > 0:
                recommendations.append(f"Add qualifiers to generalizations ({violation_types['generalization']} instances)")
            
            if violation_types.get('causal_assumption', 0) > 0:
                recommendations.append(f"Provide evidence for causal relationships ({violation_types['causal_assumption']} instances)")
        
        if qualifying_analysis['score'] < 0.3:
            recommendations.append("Increase use of qualifying language (may, might, typically, etc.)")
        
        return recommendations if recommendations else ["No specific recommendations"]
    
    def _interpret_assumption_level(self, score: float, violation_count: int) -> str:
        """Interpret assumption control level"""
        if score >= 0.8:
            return "Excellent assumption control - appropriate use of qualifying language"
        elif score >= 0.6:
            return "Good assumption control - minor improvements needed"
        elif score >= 0.4:
            return "Moderate assumption control - several violations detected"
        else:
            return "Poor assumption control - many unwarranted assumptions present"
    
    def _create_error_response(self, error_msg: str) -> Dict[str, Any]:
        """Create standardized error response"""
        return {
            "error": error_msg,
            "assumption_score": 0.5,
            "violations_found": 0,
            "violation_breakdown": {},
            "qualifying_language_score": 0.5,
            "sample_violations": [],
            "recommendations": [error_msg],
            "interpretation": "Analysis failed"
        }

# Example usage
if __name__ == "__main__":
    evaluator = AssumptionControlEvaluator()
    
    # Test cases
    test_cases = [
        "All people love technology and it always improves their lives.",
        "Studies show that exercise may help improve mental health in some cases.",
        "This approach will definitely solve the problem without any issues.",
        "Based on research, many users typically prefer this interface design."
    ]
    
    for i, response in enumerate(test_cases, 1):
        print(f"\nTest {i}: {response}")
        score, feedback = evaluator.evaluate("", response)
        print(f"Score: {score:.3f}")
        print(f"Violations: {feedback['violations_found']}")
        print(f"Recommendations: {feedback['recommendations']}")
