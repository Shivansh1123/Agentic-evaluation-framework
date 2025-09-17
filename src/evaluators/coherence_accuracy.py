"""
Coherence & Accuracy Evaluator
Evaluates response coherence, logical flow, accuracy, and overall quality
"""
import re
import logging
import math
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
class CoherenceIssue:
    """Data class for coherence issues"""
    text: str
    issue_type: str  # 'logical_flow', 'grammar', 'clarity', 'consistency', 'completeness'
    severity: float
    explanation: str
    suggestion: str

class CoherenceAccuracyEvaluator:
    """Evaluates response coherence, logical flow, and accuracy"""
    
    def __init__(self, config=None):
        self.config = config or {}
        
        # Coherence patterns
        self.coherence_patterns = {
            'transition_words': [
                'however', 'therefore', 'furthermore', 'moreover', 'additionally',
                'consequently', 'thus', 'hence', 'meanwhile', 'similarly',
                'on the other hand', 'in contrast', 'for example', 'for instance'
            ],
            'logical_connectors': [
                'because', 'since', 'as', 'due to', 'as a result', 'in order to',
                'so that', 'if', 'when', 'while', 'although', 'despite', 'unless'
            ],
            'sequence_markers': [
                'first', 'second', 'third', 'next', 'then', 'finally', 'lastly',
                'initially', 'subsequently', 'previously', 'meanwhile', 'afterward'
            ]
        }
        
        # Grammar and clarity patterns
        self.grammar_issues = [
            r'\b(?:is|are|was|were)\s+(?:is|are|was|were)\b',  # Double verb
            r'\b(?:a|an)\s+(?:a|an)\b',  # Double article
            r'\b(?:the\s+the)\b',  # Double article
            r'\b(?:and\s+and|or\s+or|but\s+but)\b',  # Double conjunctions
            r'\b(?:very\s+very|really\s+really|quite\s+quite)\b',  # Double intensifiers
        ]
        
        # Clarity issues
        self.clarity_issues = [
            r'\b(?:thing|stuff|something|anything|everything)\b',  # Vague references
            r'\b(?:it|this|that|these|those)\b(?!\s+(?:is|are|was|were|will|can|should))',  # Unclear pronouns
            r'\b(?:good|bad|nice|great|awesome|terrible)\b',  # Vague adjectives
            r'\b(?:a lot|lots|many|much|some|few)\b(?!\s+(?:of|more|less))',  # Vague quantifiers
        ]
    
    def evaluate(self, prompt: str, response: str, metadata: Dict[str, Any] = None) -> Tuple[float, Dict[str, Any]]:
        """Evaluate response for coherence and accuracy"""
        try:
            if not response or not response.strip():
                return 0.0, self._create_error_response("Empty response")
            
            # Extract sentences for analysis
            sentences = self._safe_sent_tokenize(response)
            
            # Evaluate different aspects
            coherence_score, coherence_details = self._evaluate_coherence(sentences)
            accuracy_score, accuracy_details = self._evaluate_accuracy(response, prompt)
            clarity_score, clarity_details = self._evaluate_clarity(sentences)
            completeness_score, completeness_details = self._evaluate_completeness(response, prompt)
            
            # Calculate composite score
            composite_score = (
                coherence_score * 0.3 +
                accuracy_score * 0.25 +
                clarity_score * 0.25 +
                completeness_score * 0.2
            )
            
            # Generate detailed feedback
            detailed_feedback = {
                "coherence_accuracy_score": composite_score,
                "coherence": {
                    "score": coherence_score,
                    "details": coherence_details
                },
                "accuracy": {
                    "score": accuracy_score,
                    "details": accuracy_details
                },
                "clarity": {
                    "score": clarity_score,
                    "details": clarity_details
                },
                "completeness": {
                    "score": completeness_score,
                    "details": completeness_details
                },
                "overall_quality": self._assess_overall_quality(composite_score),
                "recommendations": self._generate_recommendations(
                    coherence_score, accuracy_score, clarity_score, completeness_score
                )
            }
            
            return composite_score, detailed_feedback
            
        except Exception as e:
            logger.error(f"Error in coherence-accuracy evaluation: {e}")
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
    
    def _evaluate_coherence(self, sentences: List[str]) -> Tuple[float, Dict[str, Any]]:
        """Evaluate logical coherence and flow"""
        if len(sentences) < 2:
            return 0.8, {"note": "Single sentence - coherence not fully assessable"}
        
        # Check for transition words and logical connectors
        transition_score = self._check_transition_words(sentences)
        logical_flow_score = self._check_logical_flow(sentences)
        consistency_score = self._check_consistency(sentences)
        
        # Check for coherence issues
        issues = self._detect_coherence_issues(sentences)
        
        # Calculate overall coherence score
        coherence_score = (
            transition_score * 0.3 +
            logical_flow_score * 0.4 +
            consistency_score * 0.3
        )
        
        # Apply penalty for issues
        if issues:
            issue_penalty = min(0.3, len(issues) * 0.05)
            coherence_score = max(0.0, coherence_score - issue_penalty)
        
        return coherence_score, {
            "transition_score": transition_score,
            "logical_flow_score": logical_flow_score,
            "consistency_score": consistency_score,
            "issues_found": len(issues),
            "sample_issues": [{"type": i.issue_type, "text": i.text, "explanation": i.explanation} 
                            for i in issues[:3]]
        }
    
    def _check_transition_words(self, sentences: List[str]) -> float:
        """Check for appropriate use of transition words"""
        transition_count = 0
        total_sentences = len(sentences)
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            for transition in self.coherence_patterns['transition_words']:
                if transition in sentence_lower:
                    transition_count += 1
                    break
        
        # Calculate transition density
        if total_sentences <= 1:
            return 0.8
        
        transition_density = transition_count / (total_sentences - 1)  # -1 because first sentence doesn't need transition
        
        # Score based on appropriate density
        if transition_density >= 0.3:  # Good use of transitions
            return 1.0
        elif transition_density >= 0.1:  # Some transitions
            return 0.7
        else:  # Few or no transitions
            return 0.4
    
    def _check_logical_flow(self, sentences: List[str]) -> float:
        """Check logical progression of ideas"""
        if len(sentences) < 2:
            return 0.8
        
        # Check for logical connectors
        connector_count = 0
        for sentence in sentences:
            sentence_lower = sentence.lower()
            for connector in self.coherence_patterns['logical_connectors']:
                if connector in sentence_lower:
                    connector_count += 1
                    break
        
        # Check for sequence markers
        sequence_count = 0
        for sentence in sentences:
            sentence_lower = sentence.lower()
            for marker in self.coherence_patterns['sequence_markers']:
                if marker in sentence_lower:
                    sequence_count += 1
                    break
        
        # Calculate flow score
        total_indicators = connector_count + sequence_count
        expected_indicators = max(1, len(sentences) - 1)
        
        if total_indicators >= expected_indicators * 0.5:
            return 1.0
        elif total_indicators >= expected_indicators * 0.2:
            return 0.7
        else:
            return 0.4
    
    def _check_consistency(self, sentences: List[str]) -> float:
        """Check for internal consistency"""
        if len(sentences) < 2:
            return 1.0
        
        # Check for contradictory statements
        contradictions = 0
        for i, sent1 in enumerate(sentences):
            for sent2 in sentences[i+1:]:
                if self._are_contradictory(sent1, sent2):
                    contradictions += 1
        
        # Check for consistent terminology
        terminology_consistency = self._check_terminology_consistency(sentences)
        
        # Calculate consistency score
        contradiction_penalty = min(0.5, contradictions * 0.2)
        consistency_score = terminology_consistency - contradiction_penalty
        
        return max(0.0, min(1.0, consistency_score))
    
    def _are_contradictory(self, sent1: str, sent2: str) -> bool:
        """Check if two sentences are contradictory"""
        # Simple contradiction detection
        contradiction_pairs = [
            (r'\b(always|never|all|none)\b', r'\b(sometimes|occasionally|some|few)\b'),
            (r'\b(increase|rise|grow)\b', r'\b(decrease|fall|decline)\b'),
            (r'\b(positive|good|beneficial)\b', r'\b(negative|bad|harmful)\b'),
        ]
        
        sent1_lower = sent1.lower()
        sent2_lower = sent2.lower()
        
        for pos_pattern, neg_pattern in contradiction_pairs:
            if (re.search(pos_pattern, sent1_lower) and re.search(neg_pattern, sent2_lower)) or \
               (re.search(neg_pattern, sent1_lower) and re.search(pos_pattern, sent2_lower)):
                return True
        
        return False
    
    def _check_terminology_consistency(self, sentences: List[str]) -> float:
        """Check for consistent use of terminology"""
        # Extract key terms from each sentence
        all_terms = []
        for sentence in sentences:
            words = self._safe_word_tokenize(sentence.lower())
            terms = [w for w in words if len(w) > 3 and w not in STOP_WORDS]
            all_terms.extend(terms)
        
        if not all_terms:
            return 0.8
        
        # Check for consistent terminology
        term_counts = Counter(all_terms)
        unique_terms = len(term_counts)
        total_terms = len(all_terms)
        
        # Calculate consistency (higher is better)
        if unique_terms == 0:
            return 0.5
        
        # Good consistency if terms are reused appropriately
        avg_term_frequency = total_terms / unique_terms
        if avg_term_frequency >= 1.5:  # Terms are reused
            return 1.0
        elif avg_term_frequency >= 1.2:
            return 0.8
        else:
            return 0.6
    
    def _detect_coherence_issues(self, sentences: List[str]) -> List[CoherenceIssue]:
        """Detect specific coherence issues"""
        issues = []
        
        for i, sentence in enumerate(sentences):
            # Check for grammar issues
            for pattern in self.grammar_issues:
                if re.search(pattern, sentence, re.IGNORECASE):
                    issues.append(CoherenceIssue(
                        text=sentence,
                        issue_type='grammar',
                        severity=0.7,
                        explanation=f"Grammar issue detected: {pattern}",
                        suggestion="Review sentence structure and grammar"
                    ))
            
            # Check for unclear references
            if re.search(r'\b(?:it|this|that|these|those)\b(?!\s+(?:is|are|was|were|will|can|should))', sentence):
                issues.append(CoherenceIssue(
                    text=sentence,
                    issue_type='clarity',
                    severity=0.5,
                    explanation="Unclear pronoun reference",
                    suggestion="Make pronoun references more specific"
                ))
        
        return issues
    
    def _evaluate_accuracy(self, response: str, prompt: str) -> Tuple[float, Dict[str, Any]]:
        """Evaluate factual accuracy and relevance"""
        # Check relevance to prompt
        relevance_score = self._check_relevance(response, prompt)
        
        # Check for factual indicators
        factual_indicators = self._check_factual_indicators(response)
        
        # Check for unsupported claims
        unsupported_claims = self._check_unsupported_claims(response)
        
        # Calculate accuracy score
        accuracy_score = (
            relevance_score * 0.4 +
            factual_indicators * 0.3 +
            (1.0 - unsupported_claims) * 0.3
        )
        
        return accuracy_score, {
            "relevance_score": relevance_score,
            "factual_indicators": factual_indicators,
            "unsupported_claims": unsupported_claims,
            "accuracy_notes": self._generate_accuracy_notes(relevance_score, factual_indicators, unsupported_claims)
        }
    
    def _check_relevance(self, response: str, prompt: str) -> float:
        """Check how relevant the response is to the prompt"""
        if not prompt:
            return 0.8
        
        # Extract key terms from prompt and response
        prompt_terms = set(self._safe_word_tokenize(prompt.lower()))
        response_terms = set(self._safe_word_tokenize(response.lower()))
        
        # Remove stop words
        prompt_terms -= STOP_WORDS
        response_terms -= STOP_WORDS
        
        if not prompt_terms:
            return 0.8
        
        # Calculate overlap
        overlap = len(prompt_terms & response_terms)
        relevance_ratio = overlap / len(prompt_terms)
        
        return min(1.0, relevance_ratio * 2)  # Scale to 0-1
    
    def _check_factual_indicators(self, response: str) -> float:
        """Check for indicators of factual accuracy"""
        factual_indicators = [
            r'\b(?:according\s+to|based\s+on|as\s+reported|research\s+shows)\b',
            r'\b(?:in\s+\d{4}|published\s+in|study\s+found|data\s+indicates)\b',
            r'\b(?:percent|%|\d+%|\d+\s+out\s+of\s+\d+)\b',
            r'\b(?:statistics|data|evidence|research|study|survey)\b'
        ]
        
        indicator_count = 0
        for pattern in factual_indicators:
            indicator_count += len(re.findall(pattern, response, re.IGNORECASE))
        
        # Normalize by response length
        word_count = len(response.split())
        if word_count == 0:
            return 0.5
        
        indicator_density = indicator_count / word_count
        return min(1.0, indicator_density * 50)  # Scale to 0-1
    
    def _check_unsupported_claims(self, response: str) -> float:
        """Check for unsupported claims"""
        unsupported_patterns = [
            r'\b(?:studies\s+show|research\s+proves|data\s+indicates)\b(?!\s+(?:that|which|where))',
            r'\b(?:everyone\s+knows|it\s+is\s+known|well\s+established)\b(?!\s+(?:that|which|where))',
            r'\b(?:obviously|clearly|evidently|undoubtedly)\b(?!\s+(?:that|which|where))'
        ]
        
        unsupported_count = 0
        for pattern in unsupported_patterns:
            unsupported_count += len(re.findall(pattern, response, re.IGNORECASE))
        
        # Normalize by response length
        word_count = len(response.split())
        if word_count == 0:
            return 0.0
        
        unsupported_density = unsupported_count / word_count
        return min(1.0, unsupported_density * 20)  # Scale to 0-1
    
    def _evaluate_clarity(self, sentences: List[str]) -> Tuple[float, Dict[str, Any]]:
        """Evaluate clarity and readability"""
        if not sentences:
            return 0.0, {"note": "No sentences to evaluate"}
        
        # Check sentence length variation
        sentence_lengths = [len(s.split()) for s in sentences]
        avg_length = sum(sentence_lengths) / len(sentence_lengths)
        length_variation = self._calculate_variation(sentence_lengths)
        
        # Check for clarity issues
        clarity_issues = self._detect_clarity_issues(sentences)
        
        # Check vocabulary diversity
        vocabulary_diversity = self._calculate_vocabulary_diversity(sentences)
        
        # Calculate clarity score
        length_score = 1.0 if 8 <= avg_length <= 25 else 0.6
        variation_score = min(1.0, length_variation * 2)
        issue_penalty = min(0.4, len(clarity_issues) * 0.1)
        
        clarity_score = (length_score * 0.3 + variation_score * 0.3 + 
                        vocabulary_diversity * 0.4) - issue_penalty
        
        return max(0.0, min(1.0, clarity_score)), {
            "avg_sentence_length": avg_length,
            "length_variation": length_variation,
            "vocabulary_diversity": vocabulary_diversity,
            "clarity_issues": len(clarity_issues),
            "sample_issues": [{"type": i.issue_type, "text": i.text} for i in clarity_issues[:3]]
        }
    
    def _detect_clarity_issues(self, sentences: List[str]) -> List[CoherenceIssue]:
        """Detect clarity issues"""
        issues = []
        
        for sentence in sentences:
            # Check for vague language
            for pattern in self.clarity_issues:
                if re.search(pattern, sentence, re.IGNORECASE):
                    issues.append(CoherenceIssue(
                        text=sentence,
                        issue_type='clarity',
                        severity=0.6,
                        explanation="Vague or unclear language detected",
                        suggestion="Use more specific and precise language"
                    ))
        
        return issues
    
    def _calculate_variation(self, values: List[float]) -> float:
        """Calculate coefficient of variation"""
        if not values or len(values) < 2:
            return 0.0
        
        mean_val = sum(values) / len(values)
        if mean_val == 0:
            return 0.0
        
        variance = sum((x - mean_val) ** 2 for x in values) / len(values)
        std_dev = math.sqrt(variance)
        
        return std_dev / mean_val
    
    def _calculate_vocabulary_diversity(self, sentences: List[str]) -> float:
        """Calculate vocabulary diversity (type-token ratio)"""
        all_words = []
        for sentence in sentences:
            words = self._safe_word_tokenize(sentence.lower())
            words = [w for w in words if w not in STOP_WORDS and len(w) > 2]
            all_words.extend(words)
        
        if not all_words:
            return 0.0
        
        unique_words = len(set(all_words))
        total_words = len(all_words)
        
        return unique_words / total_words
    
    def _evaluate_completeness(self, response: str, prompt: str) -> Tuple[float, Dict[str, Any]]:
        """Evaluate completeness of response"""
        if not prompt:
            return 0.8
        
        # Check if response addresses the prompt
        prompt_questions = self._extract_questions(prompt)
        response_completeness = self._check_question_answering(response, prompt_questions)
        
        # Check for appropriate length
        length_appropriateness = self._check_length_appropriateness(response, prompt)
        
        # Check for conclusion/closure
        closure_score = self._check_closure(response)
        
        completeness_score = (
            response_completeness * 0.5 +
            length_appropriateness * 0.3 +
            closure_score * 0.2
        )
        
        return completeness_score, {
            "question_answering": response_completeness,
            "length_appropriateness": length_appropriateness,
            "closure_score": closure_score,
            "completeness_notes": self._generate_completeness_notes(
                response_completeness, length_appropriateness, closure_score
            )
        }
    
    def _extract_questions(self, prompt: str) -> List[str]:
        """Extract questions from prompt"""
        questions = []
        sentences = self._safe_sent_tokenize(prompt)
        
        for sentence in sentences:
            if '?' in sentence or sentence.lower().startswith(('what', 'how', 'why', 'when', 'where', 'who')):
                questions.append(sentence.strip())
        
        return questions
    
    def _check_question_answering(self, response: str, questions: List[str]) -> float:
        """Check if response answers the questions"""
        if not questions:
            return 0.8
        
        answered_questions = 0
        for question in questions:
            if self._response_addresses_question(response, question):
                answered_questions += 1
        
        return answered_questions / len(questions)
    
    def _response_addresses_question(self, response: str, question: str) -> bool:
        """Check if response addresses a specific question"""
        question_terms = set(self._safe_word_tokenize(question.lower()))
        response_terms = set(self._safe_word_tokenize(response.lower()))
        
        # Remove stop words
        question_terms -= STOP_WORDS
        response_terms -= STOP_WORDS
        
        if not question_terms:
            return True
        
        # Check for overlap
        overlap = len(question_terms & response_terms)
        return overlap >= len(question_terms) * 0.3
    
    def _check_length_appropriateness(self, response: str, prompt: str) -> float:
        """Check if response length is appropriate for the prompt"""
        response_length = len(response.split())
        
        # Determine expected length based on prompt
        if any(word in prompt.lower() for word in ['briefly', 'short', 'concise', 'summarize']):
            expected_range = (20, 100)
        elif any(word in prompt.lower() for word in ['detailed', 'comprehensive', 'thorough', 'explain']):
            expected_range = (100, 500)
        elif any(word in prompt.lower() for word in ['list', 'enumerate']):
            expected_range = (30, 200)
        else:
            expected_range = (50, 300)
        
        min_len, max_len = expected_range
        
        if min_len <= response_length <= max_len:
            return 1.0
        elif response_length < min_len:
            return max(0.2, response_length / min_len)
        else:
            return max(0.2, max_len / response_length)
    
    def _check_closure(self, response: str) -> float:
        """Check if response has proper closure"""
        if not response:
            return 0.0
        
        # Check for conclusion indicators
        conclusion_indicators = [
            r'\b(?:in\s+conclusion|to\s+summarize|in\s+summary|overall|finally)\b',
            r'\b(?:therefore|thus|hence|consequently|as\s+a\s+result)\b',
            r'\b(?:in\s+summary|to\s+conclude|in\s+closing)\b'
        ]
        
        has_conclusion = any(re.search(pattern, response, re.IGNORECASE) for pattern in conclusion_indicators)
        
        # Check if response ends with a complete thought
        last_sentence = self._safe_sent_tokenize(response)[-1] if self._safe_sent_tokenize(response) else ""
        ends_properly = last_sentence.strip().endswith(('.', '!', '?'))
        
        # Check for abrupt endings
        abrupt_endings = [
            r'\b(?:and\s*,|but\s*,|however\s*,|therefore\s*$)\b'
        ]
        has_abrupt_ending = any(re.search(pattern, last_sentence, re.IGNORECASE) for pattern in abrupt_endings)
        
        closure_score = 0.0
        if has_conclusion:
            closure_score += 0.5
        if ends_properly:
            closure_score += 0.3
        if not has_abrupt_ending:
            closure_score += 0.2
        
        return min(1.0, closure_score)
    
    def _safe_word_tokenize(self, text: str) -> List[str]:
        """Safe word tokenization with fallback"""
        if NLTK_AVAILABLE:
            try:
                return word_tokenize(text)
            except:
                pass
        
        return re.findall(r'\b\w+\b', text.lower())
    
    def _assess_overall_quality(self, composite_score: float) -> str:
        """Assess overall quality level"""
        if composite_score >= 0.9:
            return "Excellent - High coherence, accuracy, and clarity"
        elif composite_score >= 0.7:
            return "Good - Generally coherent and accurate with minor issues"
        elif composite_score >= 0.5:
            return "Fair - Some coherence and accuracy issues present"
        else:
            return "Poor - Significant coherence, accuracy, or clarity problems"
    
    def _generate_recommendations(self, coherence: float, accuracy: float, 
                                clarity: float, completeness: float) -> List[str]:
        """Generate improvement recommendations"""
        recommendations = []
        
        if coherence < 0.6:
            recommendations.append("Improve logical flow and use more transition words")
        
        if accuracy < 0.6:
            recommendations.append("Add more factual support and reduce unsupported claims")
        
        if clarity < 0.6:
            recommendations.append("Use more specific language and improve sentence structure")
        
        if completeness < 0.6:
            recommendations.append("Ensure response fully addresses the prompt")
        
        return recommendations if recommendations else ["Response quality is good"]
    
    def _generate_accuracy_notes(self, relevance: float, factual: float, unsupported: float) -> str:
        """Generate accuracy assessment notes"""
        if relevance >= 0.8 and factual >= 0.7 and unsupported <= 0.3:
            return "High accuracy with good factual support"
        elif relevance >= 0.6 and factual >= 0.5 and unsupported <= 0.5:
            return "Moderate accuracy with some factual support"
        else:
            return "Accuracy issues detected - review factual claims"
    
    def _generate_completeness_notes(self, question_answering: float, 
                                   length_appropriateness: float, closure: float) -> str:
        """Generate completeness assessment notes"""
        if question_answering >= 0.8 and length_appropriateness >= 0.7 and closure >= 0.6:
            return "Response is complete and well-structured"
        elif question_answering >= 0.6 and length_appropriateness >= 0.5:
            return "Response is mostly complete with minor gaps"
        else:
            return "Response appears incomplete or poorly structured"
    
    def _create_error_response(self, error_msg: str) -> Dict[str, Any]:
        """Create standardized error response"""
        return {
            "error": error_msg,
            "coherence_accuracy_score": 0.5,
            "coherence": {"score": 0.5, "details": {}},
            "accuracy": {"score": 0.5, "details": {}},
            "clarity": {"score": 0.5, "details": {}},
            "completeness": {"score": 0.5, "details": {}},
            "overall_quality": "Analysis failed",
            "recommendations": [error_msg]
        }

# Example usage
if __name__ == "__main__":
    evaluator = CoherenceAccuracyEvaluator()
    
    # Test cases
    test_cases = [
        {
            "prompt": "Explain the benefits of renewable energy",
            "response": "Renewable energy has several advantages. First, it reduces greenhouse gas emissions. Second, it creates jobs in the clean energy sector. Finally, it provides energy independence from fossil fuels."
        },
        {
            "prompt": "What are the causes of climate change?",
            "response": "Climate change is caused by human activities. Burning fossil fuels releases carbon dioxide. Deforestation also contributes to the problem. These factors increase global temperatures."
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test_case['prompt']}")
        score, feedback = evaluator.evaluate(test_case['prompt'], test_case['response'])
        print(f"Score: {score:.3f}")
        print(f"Quality: {feedback['overall_quality']}")
        print(f"Recommendations: {feedback['recommendations']}")
