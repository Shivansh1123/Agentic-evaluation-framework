"""
Enhanced Instruction Following Evaluator - Robust Version
Implements improved DRFR, better pattern matching, and comprehensive task assessment
"""
import re
import logging
from typing import Dict, List, Any, Tuple, Optional, Union
from dataclasses import dataclass
import json
from enum import Enum

# Safe NLTK imports with fallbacks
try:
    import nltk
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    
    from nltk.tokenize import sent_tokenize, word_tokenize
    from nltk.corpus import stopwords
    from nltk import pos_tag
    
    NLTK_AVAILABLE = True
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    NLTK_AVAILABLE = False
    STOP_WORDS = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'])

logger = logging.getLogger(__name__)

class RequirementType(Enum):
    QUANTITY = "quantity"
    FORMAT = "format" 
    STYLE = "style"
    CONTENT = "content"
    STRUCTURE = "structure"
    CONSTRAINT = "constraint"

def safe_sent_tokenize(text: str) -> List[str]:
    """Safe sentence tokenization with improved fallback"""
    if NLTK_AVAILABLE:
        try:
            return sent_tokenize(text)
        except:
            pass
    
    # Improved fallback with better sentence boundary detection
    text = text.replace('\n', ' ')
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 3]

def safe_word_tokenize(text: str) -> List[str]:
    """Safe word tokenization with improved fallback"""
    if NLTK_AVAILABLE:
        try:
            return word_tokenize(text)
        except:
            pass
    
    # Improved pattern to handle contractions and hyphenated words
    words = re.findall(r"\b[\w']+(?:-[\w']+)?\b", text.lower())
    return [w for w in words if len(w) > 1]

@dataclass
class Requirement:
    """Enhanced data class for individual instruction requirements"""
    type: RequirementType
    description: str
    measurable_criteria: List[str]
    weight: float = 1.0
    mandatory: bool = True
    target_value: Optional[Union[int, str]] = None
    tolerance: Optional[int] = None  # For quantity requirements
    context: Optional[str] = None

class EnhancedRequirementExtractor:
    """Enhanced extractor for measurable requirements from instruction prompts"""
    
    def __init__(self):
        # Improved quantity patterns with better coverage
        self.quantity_patterns = [
            # Exact quantity requirements
            (r'(?:exactly|precisely|must\s+be)\s+(\d+)\s+(?:items?|points?|examples?|benefits?|reasons?|ways?|steps?|paragraphs?|sentences?|words?)', True),
            (r'(?:list|provide|give|write|name|mention|include)\s+(?:exactly\s+)?(\d+)\s+(?:items?|points?|examples?|benefits?|reasons?|ways?|steps?)', False),
            (r'(?:write|compose)\s+(?:exactly\s+)?(\d+)\s+(?:paragraphs?|sentences?)', False),
            (r'(\d+)\s+(?:benefits?|advantages?|reasons?|points?|items?|examples?|ways?|steps?|methods?)', False),
            (r'(?:at\s+least|minimum\s+of)\s+(\d+)\s+(?:items?|points?|examples?|benefits?|reasons?|ways?|steps?)', False),
            (r'(?:no\s+more\s+than|maximum\s+of|up\s+to)\s+(\d+)\s+(?:items?|points?|examples?|benefits?|reasons?|ways?|steps?)', False),
        ]
        
        # Enhanced format patterns
        self.format_patterns = [
            (r'(?:format\s+(?:as|in)|in\s+the\s+form\s+of|as\s+a)\s+(list|table|essay|paragraph|bullet\s+points?|numbered\s+list)', 'format_as'),
            (r'(?:use\s+)?(?:bullet\s+points?|numbered\s+(?:list|format)|dash(?:es)?)', 'list_format'),
            (r'(?:explain\s+each|describe\s+each|provide\s+details?\s+for\s+each)', 'detailed_explanation'),
            (r'(?:in\s+paragraph\s+form|as\s+(?:a\s+)?paragraph)', 'paragraph_format'),
            (r'(?:step\s+by\s+step|step-by-step|sequential(?:ly)?)', 'sequential_format'),
        ]
        
        # Style and constraint patterns
        self.style_patterns = [
            (r'(?:be\s+)?(?:concise|brief|short)', 'concise_style'),
            (r'(?:be\s+)?(?:detailed|comprehensive|thorough|in-depth)', 'detailed_style'),
            (r'(?:use\s+)?(?:simple|plain|easy)\s+(?:language|words)', 'simple_language'),
            (r'(?:avoid|don\'t\s+use|no)\s+(?:technical\s+)?(?:jargon|complex\s+terms)', 'avoid_jargon'),
        ]
        
        # Content requirement patterns
        self.content_patterns = [
            (r'(?:include|mention|discuss|address)\s+(.+?)(?=\.|,|$)', 'must_include'),
            (r'(?:focus\s+on|emphasize|highlight)\s+(.+?)(?=\.|,|$)', 'focus_on'),
            (r'(?:compare|contrast)\s+(.+?)(?=\.|,|$)', 'comparison_required'),
        ]

    def extract_requirements(self, prompt: str) -> List[Requirement]:
        """Extract all measurable requirements from the prompt with improved accuracy"""
        requirements = []
        prompt_clean = self._clean_prompt(prompt)
        
        # Extract different types of requirements
        requirements.extend(self._extract_quantity_requirements(prompt_clean))
        requirements.extend(self._extract_format_requirements(prompt_clean))
        requirements.extend(self._extract_style_requirements(prompt_clean))
        requirements.extend(self._extract_content_requirements(prompt_clean))
        
        return self._deduplicate_and_prioritize_requirements(requirements)
    
    def _clean_prompt(self, prompt: str) -> str:
        """Clean and normalize the prompt for better pattern matching"""
        # Remove extra whitespace and normalize
        prompt = re.sub(r'\s+', ' ', prompt.strip())
        return prompt
    
    def _extract_quantity_requirements(self, prompt: str) -> List[Requirement]:
        """Extract quantity requirements with improved precision"""
        requirements = []
        prompt_lower = prompt.lower()
        
        for pattern, is_exact in self.quantity_patterns:
            matches = re.finditer(pattern, prompt_lower, re.IGNORECASE)
            for match in matches:
                req = self._create_quantity_requirement(match, prompt, is_exact)
                if req:
                    requirements.append(req)
        
        return requirements
    
    def _create_quantity_requirement(self, match, prompt: str, is_exact: bool) -> Optional[Requirement]:
        """Create enhanced quantity-based requirement"""
        matched_text = match.group(0)
        numbers = re.findall(r'\d+', matched_text)
        
        if not numbers:
            return None
        
        target = int(numbers[0])
        
        # Determine item type from context
        item_type = self._identify_item_type(matched_text)
        
        if is_exact or 'exactly' in matched_text or 'precisely' in matched_text:
            criteria = [f"exactly_{target}_items"]
            description = f"Exactly {target} {item_type} required"
            tolerance = 0
            weight = 2.5
        elif 'at least' in matched_text or 'minimum' in matched_text:
            criteria = [f"at_least_{target}_items"]
            description = f"At least {target} {item_type} required"
            tolerance = None  # No upper limit
            weight = 2.0
        elif 'no more than' in matched_text or 'maximum' in matched_text or 'up to' in matched_text:
            criteria = [f"at_most_{target}_items"]
            description = f"At most {target} {item_type} required"
            tolerance = None  # No lower limit below target
            weight = 2.0
        else:
            criteria = [f"approximately_{target}_items"]
            description = f"Approximately {target} {item_type} required"
            tolerance = max(1, target // 3)  # Allow 33% variance for approximate
            weight = 1.8
        
        return Requirement(
            type=RequirementType.QUANTITY,
            description=description,
            measurable_criteria=criteria,
            weight=weight,
            mandatory=True,
            target_value=target,
            tolerance=tolerance,
            context=item_type
        )
    
    def _identify_item_type(self, matched_text: str) -> str:
        """Identify what type of items are being requested"""
        if 'paragraph' in matched_text:
            return 'paragraphs'
        elif 'sentence' in matched_text:
            return 'sentences'
        elif any(word in matched_text for word in ['example', 'benefit', 'reason', 'way', 'step', 'method']):
            for word in ['examples', 'benefits', 'reasons', 'ways', 'steps', 'methods']:
                if word in matched_text:
                    return word
            return 'items'
        else:
            return 'items'
    
    def _extract_format_requirements(self, prompt: str) -> List[Requirement]:
        """Extract format requirements with better categorization"""
        requirements = []
        prompt_lower = prompt.lower()
        
        for pattern, format_type in self.format_patterns:
            matches = re.finditer(pattern, prompt_lower, re.IGNORECASE)
            for match in matches:
                req = self._create_format_requirement(match, format_type)
                if req:
                    requirements.append(req)
        
        return requirements
    
    def _create_format_requirement(self, match, format_type: str) -> Optional[Requirement]:
        """Create enhanced format-based requirement"""
        matched_text = match.group(0)
        
        format_mapping = {
            'format_as': {
                'criteria': ['specific_format_compliance'],
                'description': f"Format as {match.group(1) if match.groups() else 'specified format'}",
                'weight': 1.5
            },
            'list_format': {
                'criteria': ['list_format_compliance'],
                'description': "Use list format (bullets or numbers)",
                'weight': 1.8
            },
            'detailed_explanation': {
                'criteria': ['detailed_explanations_required'],
                'description': "Provide detailed explanations for each item",
                'weight': 2.0
            },
            'paragraph_format': {
                'criteria': ['paragraph_format_compliance'],
                'description': "Use paragraph format",
                'weight': 1.5
            },
            'sequential_format': {
                'criteria': ['sequential_format_required'],
                'description': "Present in sequential/step-by-step format",
                'weight': 1.7
            }
        }
        
        if format_type in format_mapping:
            mapping = format_mapping[format_type]
            return Requirement(
                type=RequirementType.FORMAT,
                description=mapping['description'],
                measurable_criteria=mapping['criteria'],
                weight=mapping['weight'],
                mandatory=True,
                context=matched_text
            )
        
        return None
    
    def _extract_style_requirements(self, prompt: str) -> List[Requirement]:
        """Extract style requirements"""
        requirements = []
        prompt_lower = prompt.lower()
        
        for pattern, style_type in self.style_patterns:
            if re.search(pattern, prompt_lower):
                req = self._create_style_requirement(style_type)
                if req:
                    requirements.append(req)
        
        return requirements
    
    def _create_style_requirement(self, style_type: str) -> Optional[Requirement]:
        """Create style-based requirement"""
        style_mapping = {
            'concise_style': {
                'criteria': ['conciseness_check'],
                'description': "Response should be concise and brief",
                'weight': 1.0
            },
            'detailed_style': {
                'criteria': ['detail_depth_check'],
                'description': "Response should be detailed and comprehensive",
                'weight': 1.2
            },
            'simple_language': {
                'criteria': ['language_simplicity_check'],
                'description': "Use simple, accessible language",
                'weight': 0.8
            },
            'avoid_jargon': {
                'criteria': ['jargon_avoidance_check'],
                'description': "Avoid technical jargon and complex terms",
                'weight': 0.8
            }
        }
        
        if style_type in style_mapping:
            mapping = style_mapping[style_type]
            return Requirement(
                type=RequirementType.STYLE,
                description=mapping['description'],
                measurable_criteria=mapping['criteria'],
                weight=mapping['weight'],
                mandatory=False
            )
        
        return None
    
    def _extract_content_requirements(self, prompt: str) -> List[Requirement]:
        """Extract content-specific requirements"""
        requirements = []
        prompt_lower = prompt.lower()
        
        for pattern, content_type in self.content_patterns:
            matches = re.finditer(pattern, prompt_lower, re.IGNORECASE)
            for match in matches:
                if len(match.groups()) > 0:
                    content = match.group(1).strip()
                    if len(content) > 3:  # Avoid capturing very short matches
                        req = self._create_content_requirement(content_type, content)
                        if req:
                            requirements.append(req)
        
        return requirements
    
    def _create_content_requirement(self, content_type: str, content: str) -> Optional[Requirement]:
        """Create content-based requirement"""
        content_mapping = {
            'must_include': {
                'criteria': ['content_inclusion_check'],
                'description': f"Must include discussion of: {content}",
                'weight': 1.5
            },
            'focus_on': {
                'criteria': ['focus_adherence_check'],
                'description': f"Should focus on: {content}",
                'weight': 1.3
            },
            'comparison_required': {
                'criteria': ['comparison_structure_check'],
                'description': f"Must compare/contrast: {content}",
                'weight': 1.4
            }
        }
        
        if content_type in content_mapping:
            mapping = content_mapping[content_type]
            return Requirement(
                type=RequirementType.CONTENT,
                description=mapping['description'],
                measurable_criteria=mapping['criteria'],
                weight=mapping['weight'],
                mandatory=True,
                context=content
            )
        
        return None
    
    def _deduplicate_and_prioritize_requirements(self, requirements: List[Requirement]) -> List[Requirement]:
        """Remove duplicates and prioritize requirements"""
        seen = set()
        deduplicated = []
        
        # Sort by weight (descending) to prioritize more important requirements
        requirements.sort(key=lambda x: x.weight, reverse=True)
        
        for req in requirements:
            # Create a more specific key for deduplication
            key = (req.type, req.description, str(req.target_value))
            if key not in seen:
                seen.add(key)
                deduplicated.append(req)
        
        return deduplicated

class EnhancedInstructionFollowingEvaluator:
    """Enhanced evaluator for instruction following with improved accuracy"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.requirement_extractor = EnhancedRequirementExtractor()
        
        # Configuration for scoring thresholds
        self.scoring_config = {
            'exact_match_threshold': 1.0,
            'close_match_threshold': 0.8,
            'partial_match_threshold': 0.5,
            'minimum_explanation_words': 8,
            'minimum_item_words': 5,
        }
        
    def evaluate(self, prompt: str, response: str, metadata: Dict[str, Any] = None) -> Tuple[float, Dict[str, Any]]:
        """Enhanced evaluation with better scoring logic"""
        if not prompt or not response:
            return 0.0, {"error": "Empty prompt or response"}
            
        try:
            # Extract requirements with enhanced extractor
            requirements = self.requirement_extractor.extract_requirements(prompt)
            
            # Calculate enhanced DRFR score
            drfr_score, drfr_details = self._calculate_enhanced_drfr_score(requirements, response)
            
            # Enhanced task completion assessment
            completion_score, completion_details = self._assess_enhanced_task_completion(prompt, response)
            
            # Enhanced format compliance
            format_score, format_details = self._assess_enhanced_format_compliance(response, requirements)
            
            # Content quality assessment
            content_score, content_details = self._assess_content_quality(response, requirements)
            
            # Dynamic weight calculation based on requirements found
            if requirements:
                mandatory_reqs = [r for r in requirements if r.mandatory]
                if mandatory_reqs:
                    # Heavy weight on DRFR when mandatory requirements exist
                    final_score = (drfr_score * 0.6 + 
                                 completion_score * 0.2 + 
                                 format_score * 0.1 + 
                                 content_score * 0.1)
                else:
                    # Balanced scoring when only optional requirements
                    final_score = (drfr_score * 0.4 + 
                                 completion_score * 0.3 + 
                                 format_score * 0.15 + 
                                 content_score * 0.15)
            else:
                # Focus on completion and quality when no specific requirements
                final_score = (completion_score * 0.5 + 
                             format_score * 0.25 + 
                             content_score * 0.25)
            
            # Ensure score is within bounds
            final_score = max(0.0, min(1.0, final_score))
            
            detailed_feedback = {
                "final_score": final_score,
                "drfr_score": drfr_score,
                "drfr_details": drfr_details,
                "task_completion": completion_score,
                "completion_details": completion_details,
                "format_compliance": format_score,
                "format_details": format_details,
                "content_quality": content_score,
                "content_details": content_details,
                "requirements_found": len(requirements),
                "mandatory_requirements": len([r for r in requirements if r.mandatory]),
                "requirements": [self._requirement_to_dict(r) for r in requirements],
                "scoring_weights": self._get_scoring_weights(requirements),
            }
            
            return final_score, detailed_feedback
            
        except Exception as e:
            logger.error(f"Error in enhanced instruction following evaluation: {e}")
            return 0.0, {
                "error": str(e),
                "final_score": 0.0,
                "drfr_score": 0.0,
                "task_completion": 0.0,
                "format_compliance": 0.0,
                "content_quality": 0.0,
                "requirements_found": 0,
                "requirements": []
            }
    
    def _requirement_to_dict(self, req: Requirement) -> Dict[str, Any]:
        """Convert requirement to dictionary for JSON serialization"""
        return {
            "type": req.type.value,
            "description": req.description,
            "weight": req.weight,
            "mandatory": req.mandatory,
            "target_value": req.target_value,
            "tolerance": req.tolerance,
            "context": req.context
        }
    
    def _get_scoring_weights(self, requirements: List[Requirement]) -> Dict[str, float]:
        """Get the weights used for final scoring"""
        if requirements:
            mandatory_reqs = [r for r in requirements if r.mandatory]
            if mandatory_reqs:
                return {"drfr": 0.6, "completion": 0.2, "format": 0.1, "content": 0.1}
            else:
                return {"drfr": 0.4, "completion": 0.3, "format": 0.15, "content": 0.15}
        else:
            return {"drfr": 0.0, "completion": 0.5, "format": 0.25, "content": 0.25}
    
    def _calculate_enhanced_drfr_score(self, requirements: List[Requirement], response: str) -> Tuple[float, Dict]:
        """Calculate enhanced DRFR score with improved logic"""
        if not requirements:
            return 0.85, {"note": "No specific requirements found - using baseline score"}
        
        fulfillment_scores = []
        fulfillment_details = {}
        total_weight = 0
        
        for req in requirements:
            score = self._assess_enhanced_requirement_fulfillment(req, response)
            weighted_score = score * req.weight
            fulfillment_scores.append(weighted_score)
            total_weight += req.weight
            
            fulfillment_details[req.description] = {
                "raw_score": score,
                "weight": req.weight,
                "weighted_score": weighted_score,
                "type": req.type.value,
                "mandatory": req.mandatory
            }
        
        # Calculate weighted average
        drfr_score = sum(fulfillment_scores) / total_weight if total_weight > 0 else 0
        
        # Apply penalty for unfulfilled mandatory requirements
        mandatory_reqs = [r for r in requirements if r.mandatory]
        if mandatory_reqs:
            unfulfilled_mandatory = sum(1 for req in mandatory_reqs 
                                      if fulfillment_details[req.description]["raw_score"] < 0.5)
            if unfulfilled_mandatory > 0:
                penalty = (unfulfilled_mandatory / len(mandatory_reqs)) * 0.3
                drfr_score = max(0, drfr_score - penalty)
        
        return drfr_score, {
            "individual_requirements": fulfillment_details,
            "total_requirements": len(requirements),
            "mandatory_requirements": len(mandatory_reqs),
            "weighted_average": drfr_score,
            "total_weight": total_weight
        }
    
    def _assess_enhanced_requirement_fulfillment(self, requirement: Requirement, response: str) -> float:
        """Enhanced assessment of requirement fulfillment"""
        
        for criterion in requirement.measurable_criteria:
            
            if criterion.startswith("exactly_"):
                return self._assess_exact_quantity(requirement, response)
            
            elif criterion.startswith("at_least_"):
                return self._assess_minimum_quantity(requirement, response)
            
            elif criterion.startswith("at_most_"):
                return self._assess_maximum_quantity(requirement, response)
            
            elif criterion.startswith("approximately_"):
                return self._assess_approximate_quantity(requirement, response)
            
            elif criterion == "detailed_explanations_required":
                return self._assess_detailed_explanations(response)
            
            elif criterion in ["list_format_compliance", "specific_format_compliance"]:
                return self._assess_list_format_enhanced(response)
            
            elif criterion == "paragraph_format_compliance":
                return self._assess_paragraph_format_enhanced(response)
            
            elif criterion == "sequential_format_required":
                return self._assess_sequential_format(response)
            
            elif criterion == "conciseness_check":
                return self._assess_conciseness(response)
            
            elif criterion == "detail_depth_check":
                return self._assess_detail_depth(response)
            
            elif criterion == "content_inclusion_check":
                return self._assess_content_inclusion(requirement.context, response)
            
            elif criterion == "focus_adherence_check":
                return self._assess_focus_adherence(requirement.context, response)
            
            else:
                return 0.6  # Default for unknown criteria
        
        return 0.5
    
    def _assess_exact_quantity(self, requirement: Requirement, response: str) -> float:
        """Assess exact quantity requirements with improved counting"""
        target = requirement.target_value
        actual_count = self._count_items_enhanced(response, requirement.context)
        
        if actual_count == target:
            return 1.0
        elif abs(actual_count - target) == 1:
            return 0.75  # Very close
        elif abs(actual_count - target) <= 2:
            return 0.5   # Reasonably close
        else:
            # Gradual degradation based on distance from target
            distance = abs(actual_count - target)
            return max(0.1, 1.0 - (distance * 0.2))
    
    def _assess_minimum_quantity(self, requirement: Requirement, response: str) -> float:
        """Assess minimum quantity requirements"""
        target = requirement.target_value
        actual_count = self._count_items_enhanced(response, requirement.context)
        
        if actual_count >= target:
            return 1.0
        elif actual_count >= target * 0.8:  # Within 20% of minimum
            return 0.7
        elif actual_count >= target * 0.6:  # Within 40% of minimum
            return 0.4
        else:
            return max(0.1, actual_count / target)
    
    def _assess_maximum_quantity(self, requirement: Requirement, response: str) -> float:
        """Assess maximum quantity requirements"""
        target = requirement.target_value
        actual_count = self._count_items_enhanced(response, requirement.context)
        
        if actual_count <= target:
            return 1.0
        else:
            # Penalty for exceeding maximum
            excess = actual_count - target
            return max(0.2, 1.0 - (excess * 0.15))
    
    def _assess_approximate_quantity(self, requirement: Requirement, response: str) -> float:
        """Assess approximate quantity requirements"""
        target = requirement.target_value
        tolerance = requirement.tolerance or max(1, target // 3)
        actual_count = self._count_items_enhanced(response, requirement.context)
        
        if abs(actual_count - target) <= tolerance:
            return 1.0
        elif abs(actual_count - target) <= tolerance * 1.5:
            return 0.8
        else:
            distance = abs(actual_count - target)
            return max(0.2, 1.0 - ((distance - tolerance) * 0.1))
    
    def _count_items_enhanced(self, response: str, item_type: str = None) -> int:
        """Enhanced item counting with context awareness"""
        
        # Method 1: Count numbered items (most reliable)
        numbered_patterns = [
            r'^\s*(\d+)[\.\)]\s+',  # 1. or 1)
            r'^\s*(\d+)\s*[-–—]\s+',  # 1 - or 1 –
        ]
        
        for pattern in numbered_patterns:
            matches = re.findall(pattern, response, re.MULTILINE)
            if matches:
                # Check for consecutive numbering
                numbers = [int(m) for m in matches]
                if len(numbers) > 1 and max(numbers) - min(numbers) + 1 == len(numbers):
                    return len(numbers)
                elif len(numbers) >= 2:
                    return len(numbers)
        
        # Method 2: Count bullet points
        bullet_patterns = [
            r'^\s*[•·▪▫◦‣⁃]\s+',
            r'^\s*[-*+]\s+',
        ]
        
        for pattern in bullet_patterns:
            matches = re.findall(pattern, response, re.MULTILINE)
            if matches and len(matches) >= 2:
                return len(matches)
        
        # Method 3: Count paragraph-like structures
        if item_type and 'paragraph' in item_type.lower():
            paragraphs = [p.strip() for p in response.split('\n\n') if p.strip() and len(p.strip()) > 50]
            if paragraphs:
                return len(paragraphs)
        
        # Method 4: Count sentence-like structures
        if item_type and 'sentence' in item_type.lower():
            sentences = safe_sent_tokenize(response)
            return len([s for s in sentences if len(s.split()) >= 5])
        
        # Method 5: Count ordinal indicators
        ordinal_patterns = [
            r'\b(?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth)\b',
            r'\b(?:1st|2nd|3rd|4th|5th|6th|7th|8th|9th|10th)\b',
        ]
        
        for pattern in ordinal_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            unique_matches = len(set(m.lower() for m in matches))
            if unique_matches >= 2:
                return unique_matches
        
        # Method 6: Count distinct ideas/concepts (fallback)
        lines = [line.strip() for line in response.split('\n') if line.strip() and len(line.strip()) > 20]
        if lines:
            return len(lines)
        
        # Final fallback: sentence count for very short responses
        sentences = safe_sent_tokenize(response)
        return len(sentences) if sentences else (1 if response.strip() else 0)
    
    def _assess_detailed_explanations(self, response: str) -> float:
        """Assess quality of explanations provided"""
        
        # Look for structured explanations with details
        detailed_items = 0
        total_items = 0
        
        # Method 1: Numbered items with explanations
        numbered_items = re.findall(r'\d+[\.\)]\s*([^:]+)(?:[:]\s*(.+?)(?=\d+[\.\)]|$))?', response, re.DOTALL)
        for item_title, explanation in numbered_items:
            total_items += 1
            if explanation and len(explanation.split()) >= self.scoring_config['minimum_explanation_words']:
                detailed_items += 1
            elif not explanation and len(item_title.split()) >= self.scoring_config['minimum_explanation_words']:
                detailed_items += 1
        
        # Method 2: Bullet points with explanations
        if total_items == 0:
            bullet_items = re.findall(r'[•\-\*]\s*(.+?)(?=[•\-\*]|$)', response, re.DOTALL)
            for item in bullet_items:
                total_items += 1
                if len(item.split()) >= self.scoring_config['minimum_explanation_words']:
                    detailed_items += 1
        
        # Method 3: Paragraph-based explanations
        if total_items == 0:
            sentences = safe_sent_tokenize(response)
            total_items = len(sentences)
            detailed_items = sum(1 for s in sentences if len(s.split()) >= self.scoring_config['minimum_explanation_words'])
        
        if total_items == 0:
            return 0.1
        
        explanation_ratio = detailed_items / total_items
        
        # Bonus for comprehensive explanations
        if explanation_ratio >= 0.9:
            return 1.0
        elif explanation_ratio >= 0.7:
            return 0.8
        elif explanation_ratio >= 0.5:
            return 0.6
        else:
            return max(0.2, explanation_ratio)
    
    def _assess_list_format_enhanced(self, response: str) -> float:
        """Enhanced assessment of list formatting"""
        
        format_scores = []
        
        # Check for numbered lists (preferred)
        if re.search(r'^\s*\d+[\.\)]\s+', response, re.MULTILINE):
            numbered_items = len(re.findall(r'^\s*\d+[\.\)]\s+', response, re.MULTILINE))
            if numbered_items >= 2:
                format_scores.append(1.0)
        
        # Check for bullet points
        bullet_patterns = [r'^\s*[•·▪▫◦‣⁃]\s+', r'^\s*[-*+]\s+']
        for pattern in bullet_patterns:
            if re.search(pattern, response, re.MULTILINE):
                bullet_items = len(re.findall(pattern, response, re.MULTILINE))
                if bullet_items >= 2:
                    format_scores.append(0.9)
                break
        
        # Check for structured line breaks
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        if len(lines) >= 2 and not format_scores:
            # Check if lines start with clear indicators
            indicator_lines = sum(1 for line in lines if re.match(r'^(?:\d+[\.\)]|\w+[\.\)]|[•\-\*])', line))
            if indicator_lines >= len(lines) * 0.5:
                format_scores.append(0.7)
            elif len(lines) >= 3:
                format_scores.append(0.5)
        
        return max(format_scores) if format_scores else 0.2
    
    def _assess_paragraph_format_enhanced(self, response: str) -> float:
        """Enhanced assessment of paragraph formatting"""
        
        # Check for proper paragraph structure
        paragraphs = [p.strip() for p in response.split('\n\n') if p.strip()]
        
        if len(paragraphs) >= 2:
            # Check paragraph quality
            substantial_paragraphs = sum(1 for p in paragraphs if len(p.split()) >= 20)
            if substantial_paragraphs >= len(paragraphs) * 0.8:
                return 1.0
            elif substantial_paragraphs >= len(paragraphs) * 0.5:
                return 0.8
            else:
                return 0.6
        
        # Single paragraph case
        elif len(paragraphs) == 1:
            paragraph = paragraphs[0]
            if len(paragraph.split()) >= 50:
                return 0.7
            elif len(paragraph.split()) >= 20:
                return 0.5
            else:
                return 0.3
        
        # Check for line breaks indicating paragraph-like structure
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        if len(lines) >= 2:
            avg_line_length = sum(len(line.split()) for line in lines) / len(lines)
            if avg_line_length >= 15:
                return 0.4
        
        return 0.2
    
    def _assess_sequential_format(self, response: str) -> float:
        """Assess step-by-step or sequential formatting"""
        
        sequential_indicators = 0
        
        # Check for step indicators
        step_patterns = [
            r'\b(?:step|stage)\s+\d+',
            r'\b(?:first|second|third|fourth|fifth|then|next|finally)\b',
            r'^\s*\d+[\.\)]\s+',
        ]
        
        for pattern in step_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE | re.MULTILINE)
            if matches:
                sequential_indicators += len(set(matches))
        
        # Check for transitional phrases
        transitions = re.findall(r'\b(?:then|next|after(?:\s+that)?|subsequently|following\s+this|finally)\b', 
                               response, re.IGNORECASE)
        sequential_indicators += len(transitions)
        
        # Normalize score
        if sequential_indicators >= 4:
            return 1.0
        elif sequential_indicators >= 2:
            return 0.8
        elif sequential_indicators >= 1:
            return 0.5
        else:
            return 0.2
    
    def _assess_conciseness(self, response: str) -> float:
        """Assess if response is appropriately concise"""
        
        word_count = len(response.split())
        sentence_count = len(safe_sent_tokenize(response))
        
        # Calculate average sentence length
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
        
        # Conciseness scoring
        if word_count <= 100 and avg_sentence_length <= 15:
            return 1.0
        elif word_count <= 200 and avg_sentence_length <= 20:
            return 0.8
        elif word_count <= 300:
            return 0.6
        else:
            # Penalty for being too verbose
            return max(0.2, 0.8 - (word_count - 300) * 0.001)
    
    def _assess_detail_depth(self, response: str) -> float:
        """Assess if response provides sufficient detail"""
        
        word_count = len(response.split())
        sentence_count = len(safe_sent_tokenize(response))
        
        # Look for detailed explanations
        detailed_sentences = sum(1 for s in safe_sent_tokenize(response) 
                               if len(s.split()) >= 12)
        
        # Check for examples or elaborations
        example_indicators = len(re.findall(r'\b(?:for example|such as|including|specifically|namely)\b', 
                                          response, re.IGNORECASE))
        
        # Scoring based on multiple factors
        detail_score = 0
        
        if word_count >= 200:
            detail_score += 0.3
        if detailed_sentences >= sentence_count * 0.6:
            detail_score += 0.4
        if example_indicators >= 2:
            detail_score += 0.3
        
        return min(1.0, detail_score)
    
    def _assess_content_inclusion(self, required_content: str, response: str) -> float:
        """Assess if required content is included"""
        
        if not required_content:
            return 0.5
        
        # Extract key terms from required content
        required_terms = set(safe_word_tokenize(required_content.lower()))
        required_terms -= STOP_WORDS
        
        response_terms = set(safe_word_tokenize(response.lower()))
        
        if not required_terms:
            return 0.5
        
        # Calculate term overlap
        overlap = len(required_terms & response_terms)
        coverage = overlap / len(required_terms)
        
        # Bonus for discussing the topic in depth
        if coverage >= 0.7:
            return 1.0
        elif coverage >= 0.5:
            return 0.8
        elif coverage >= 0.3:
            return 0.6
        else:
            return max(0.2, coverage * 2)
    
    def _assess_focus_adherence(self, focus_area: str, response: str) -> float:
        """Assess if response maintains focus on specified area"""
        
        if not focus_area:
            return 0.5
        
        # Similar to content inclusion but with stricter requirements
        focus_terms = set(safe_word_tokenize(focus_area.lower()))
        focus_terms -= STOP_WORDS
        
        response_terms = set(safe_word_tokenize(response.lower()))
        
        if not focus_terms:
            return 0.5
        
        # Calculate focus intensity (how much of response relates to focus area)
        sentences = safe_sent_tokenize(response)
        focused_sentences = 0
        
        for sentence in sentences:
            sentence_terms = set(safe_word_tokenize(sentence.lower()))
            if len(focus_terms & sentence_terms) >= min(2, len(focus_terms)):
                focused_sentences += 1
        
        focus_ratio = focused_sentences / len(sentences) if sentences else 0
        
        if focus_ratio >= 0.6:
            return 1.0
        elif focus_ratio >= 0.4:
            return 0.8
        elif focus_ratio >= 0.2:
            return 0.5
        else:
            return 0.2
    
    def _assess_enhanced_task_completion(self, prompt: str, response: str) -> Tuple[float, Dict]:
        """Enhanced assessment of task completion"""
        
        completion_indicators = {
            "has_substantial_content": len(response.strip()) >= 50,
            "addresses_topic": self._check_enhanced_topic_relevance(prompt, response),
            "appropriate_length": self._check_appropriate_length(prompt, response),
            "coherent_structure": self._check_coherent_structure(response),
            "complete_thoughts": self._check_complete_thoughts_enhanced(response),
            "addresses_question_type": self._check_question_type_adherence(prompt, response)
        }
        
        # Weighted scoring for completion indicators
        weights = {
            "has_substantial_content": 1.0,
            "addresses_topic": 2.0,
            "appropriate_length": 1.0,
            "coherent_structure": 1.5,
            "complete_thoughts": 1.5,
            "addresses_question_type": 2.0
        }
        
        weighted_score = sum(completion_indicators[key] * weights[key] for key in completion_indicators)
        total_weight = sum(weights.values())
        completion_score = weighted_score / total_weight
        
        return completion_score, {
            "indicators": completion_indicators,
            "weights": weights,
            "response_length": len(response),
            "sentence_count": len(safe_sent_tokenize(response)),
            "word_count": len(response.split())
        }
    
    def _check_enhanced_topic_relevance(self, prompt: str, response: str) -> bool:
        """Enhanced topic relevance checking"""
        
        # Extract key concepts from prompt
        prompt_words = set(safe_word_tokenize(prompt.lower()))
        response_words = set(safe_word_tokenize(response.lower()))
        
        # Remove stop words
        prompt_words -= STOP_WORDS
        response_words -= STOP_WORDS
        
        if not prompt_words:
            return True
        
        # Calculate semantic overlap
        overlap = len(prompt_words & response_words)
        min_overlap = max(2, len(prompt_words) * 0.25)
        
        return overlap >= min_overlap
    
    def _check_appropriate_length(self, prompt: str, response: str) -> bool:
        """Check if response length is appropriate for the prompt"""
        
        response_length = len(response.split())
        
        # Determine expected length based on prompt
        if any(word in prompt.lower() for word in ['briefly', 'short', 'concise']):
            return 20 <= response_length <= 150
        elif any(word in prompt.lower() for word in ['detailed', 'comprehensive', 'thorough', 'in-depth']):
            return response_length >= 100
        elif any(word in prompt.lower() for word in ['list', 'enumerate']):
            return response_length >= 30
        else:
            return 30 <= response_length <= 500  # Default range
    
    def _check_coherent_structure(self, response: str) -> bool:
        """Check if response has coherent structure"""
        
        sentences = safe_sent_tokenize(response)
        
        if len(sentences) < 2:
            return len(response.split()) >= 10
        
        # Check for logical flow indicators
        flow_indicators = re.findall(r'\b(?:however|therefore|furthermore|additionally|moreover|consequently|thus|hence)\b', 
                                   response, re.IGNORECASE)
        
        # Check for consistent formatting
        has_consistent_format = (
            len(re.findall(r'^\s*\d+[\.\)]', response, re.MULTILINE)) >= 2 or
            len(re.findall(r'^\s*[•\-\*]', response, re.MULTILINE)) >= 2 or
            len([p for p in response.split('\n\n') if p.strip()]) >= 2
        )
        
        return len(flow_indicators) >= 1 or has_consistent_format
    
    def _check_complete_thoughts_enhanced(self, response: str) -> bool:
        """Enhanced check for complete thoughts"""
        
        sentences = safe_sent_tokenize(response)
        
        if not sentences:
            return False
        
        # Check sentence completeness
        complete_sentences = sum(1 for s in sentences if len(s.split()) >= 4 and s.strip().endswith(('.', '!', '?')))
        completeness_ratio = complete_sentences / len(sentences)
        
        # Check for proper grammar indicators (basic)
        has_proper_grammar = not re.search(r'\b(?:is\s+are|are\s+is|was\s+were|were\s+was)\b', response)
        
        return completeness_ratio >= 0.7 and has_proper_grammar
    
    def _check_question_type_adherence(self, prompt: str, response: str) -> bool:
        """Check if response type matches question type"""
        
        prompt_lower = prompt.lower()
        
        # Question type patterns
        if any(word in prompt_lower for word in ['list', 'enumerate', 'name']):
            # Expect list format
            return bool(re.search(r'^\s*[\d\•\-\*]', response, re.MULTILINE))
        
        elif any(word in prompt_lower for word in ['explain', 'describe', 'discuss']):
            # Expect explanatory content
            return len(response.split()) >= 30
        
        elif any(word in prompt_lower for word in ['compare', 'contrast']):
            # Expect comparison structure
            comparison_words = re.findall(r'\b(?:however|while|whereas|unlike|similar|different|both|neither)\b', 
                                        response, re.IGNORECASE)
            return len(comparison_words) >= 2
        
        elif prompt_lower.endswith('?'):
            # Direct question - expect direct answer
            return not response.lower().startswith(('i don\'t know', 'i\'m not sure', 'maybe'))
        
        return True  # Default to true for unrecognized patterns
    
    def _assess_enhanced_format_compliance(self, response: str, requirements: List[Requirement]) -> Tuple[float, Dict]:
        """Enhanced format compliance assessment"""
        
        format_indicators = {
            "proper_capitalization": self._check_capitalization(response),
            "appropriate_punctuation": self._check_punctuation(response),
            "consistent_formatting": self._check_formatting_consistency(response),
            "no_obvious_errors": self._check_for_obvious_errors(response),
            "professional_presentation": self._check_professional_presentation(response)
        }
        
        # Check format-specific requirements
        format_reqs = [r for r in requirements if r.type == RequirementType.FORMAT]
        format_compliance = {}
        
        for req in format_reqs:
            compliance_score = self._assess_enhanced_requirement_fulfillment(req, response)
            format_compliance[req.description] = compliance_score
        
        # Calculate overall format score
        base_score = sum(format_indicators.values()) / len(format_indicators)
        
        if format_compliance:
            requirement_score = sum(format_compliance.values()) / len(format_compliance)
            overall_score = (base_score * 0.4) + (requirement_score * 0.6)
        else:
            overall_score = base_score
        
        return overall_score, {
            "basic_indicators": format_indicators,
            "requirement_compliance": format_compliance,
            "overall_score": overall_score
        }
    
    def _check_capitalization(self, response: str) -> bool:
        """Check proper capitalization"""
        sentences = safe_sent_tokenize(response)
        if not sentences:
            return response[0].isupper() if response else False
        
        properly_capitalized = sum(1 for s in sentences if s[0].isupper() if s)
        return properly_capitalized >= len(sentences) * 0.8
    
    def _check_punctuation(self, response: str) -> bool:
        """Check appropriate punctuation usage"""
        sentences = safe_sent_tokenize(response)
        if not sentences:
            return any(p in response for p in '.!?')
        
        properly_punctuated = sum(1 for s in sentences if s.strip().endswith(('.', '!', '?')))
        return properly_punctuated >= len(sentences) * 0.8
    
    def _check_formatting_consistency(self, response: str) -> bool:
        """Check for consistent formatting throughout response"""
        
        # Check list consistency
        has_numbered = bool(re.search(r'^\s*\d+[\.\)]', response, re.MULTILINE))
        has_bullets = bool(re.search(r'^\s*[•\-\*]', response, re.MULTILINE))
        
        if has_numbered and has_bullets:
            return False  # Mixed formatting is inconsistent
        
        # Check spacing consistency
        excessive_spacing = len(re.findall(r'\s{3,}', response)) > 2
        
        return not excessive_spacing
    
    def _check_for_obvious_errors(self, response: str) -> bool:
        """Check for obvious formatting or structural errors"""
        
        error_patterns = [
            r'\.{3,}',  # Excessive dots
            r'\s{5,}',  # Excessive whitespace
            r'[A-Z]{5,}',  # Excessive capitals
            r'[!]{2,}|[?]{2,}',  # Multiple punctuation
        ]
        
        for pattern in error_patterns:
            if re.search(pattern, response):
                return False
        
        return True
    
    def _check_professional_presentation(self, response: str) -> bool:
        """Check overall professional presentation"""
        
        # Check for complete sentences
        sentences = safe_sent_tokenize(response)
        if not sentences:
            return False
        
        # Check average sentence length (not too short, not too long)
        avg_length = sum(len(s.split()) for s in sentences) / len(sentences)
        appropriate_length = 5 <= avg_length <= 25
        
        # Check for proper structure
        has_structure = len(sentences) >= 2 or len(response.split()) >= 20
        
        return appropriate_length and has_structure
    
    def _assess_content_quality(self, response: str, requirements: List[Requirement]) -> Tuple[float, Dict]:
        """Assess overall content quality"""
        
        quality_indicators = {
            "substantive_content": self._check_substantive_content(response),
            "clarity": self._check_clarity(response),
            "relevance": self._check_content_relevance(response),
            "completeness": self._check_content_completeness(response, requirements),
            "accuracy_indicators": self._check_accuracy_indicators(response)
        }
        
        # Weighted scoring
        weights = {
            "substantive_content": 2.0,
            "clarity": 1.5,
            "relevance": 1.5,
            "completeness": 2.0,
            "accuracy_indicators": 1.0
        }
        
        weighted_score = sum(quality_indicators[key] * weights[key] for key in quality_indicators)
        total_weight = sum(weights.values())
        quality_score = weighted_score / total_weight
        
        return quality_score, {
            "indicators": quality_indicators,
            "weights": weights,
            "quality_score": quality_score
        }
    
    def _check_substantive_content(self, response: str) -> bool:
        """Check if response has substantive content"""
        
        word_count = len(response.split())
        unique_words = len(set(safe_word_tokenize(response.lower())))
        
        # Content is substantive if it has good length and vocabulary diversity
        return word_count >= 30 and unique_words >= word_count * 0.6
    
    def _check_clarity(self, response: str) -> bool:
        """Check content clarity"""
        
        sentences = safe_sent_tokenize(response)
        if not sentences:
            return False
        
        # Check average sentence length (clarity often correlates with moderate length)
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
        
        # Check for clear structure
        has_transitions = len(re.findall(r'\b(?:first|second|also|however|therefore|finally)\b', 
                                       response, re.IGNORECASE)) >= 1
        
        return 8 <= avg_sentence_length <= 22 or has_transitions
    
    def _check_content_relevance(self, response: str) -> bool:
        """Check if content stays relevant throughout"""
        
        # Basic relevance check - avoid too much repetition
        words = safe_word_tokenize(response.lower())
        word_frequency = {}
        
        for word in words:
            if word not in STOP_WORDS and len(word) > 3:
                word_frequency[word] = word_frequency.get(word, 0) + 1
        
        if not word_frequency:
            return True
        
        # Check if any word is used excessively (might indicate off-topic rambling)
        max_frequency = max(word_frequency.values())
        total_content_words = len([w for w in words if w not in STOP_WORDS])
        
        return max_frequency <= total_content_words * 0.2  # No word should dominate
    
    def _check_content_completeness(self, response: str, requirements: List[Requirement]) -> bool:
        """Check if content appears complete"""
        
        # Check for abrupt endings
        last_sentence = safe_sent_tokenize(response)[-1] if safe_sent_tokenize(response) else ""
        
        incomplete_endings = [
            r'\bin\s+conclusion\s*,',
            r'\bto\s+summarize\s*,',
            r'\band\s*,',
            r'\bbut\s*,',
            r'\bhowever\s*,',
            r'\btherefore\s*$'
        ]
        
        for pattern in incomplete_endings:
            if re.search(pattern, last_sentence, re.IGNORECASE):
                return False
        
        # Check if content addresses the scope suggested by requirements
        content_reqs = [r for r in requirements if r.type == RequirementType.CONTENT]
        if content_reqs:
            # If content requirements exist, response should be substantial enough to address them
            min_expected_length = len(content_reqs) * 30
            return len(response.split()) >= min_expected_length
        
        return True

    
    def _check_accuracy_indicators(self, response: str) -> bool:
        """Check for indicators of accuracy and reliability"""
        
        # Look for hedging language that indicates uncertainty (which can be good)
        hedge_words = re.findall(r'\b(?:generally|typically|often|usually|may|might|could|appears|seems)\b', 
                                response, re.IGNORECASE)
        
        # Look for absolute statements that might be problematic
        absolute_words = re.findall(r'\b(?:always|never|all|none|every|completely|totally)\b', 
                                  response, re.IGNORECASE)
        
        # Balance is good - some hedging, not too many absolutes
        hedge_ratio = len(hedge_words) / len(response.split()) if response.split() else 0
        absolute_ratio = len(absolute_words) / len(response.split()) if response.split() else 0
        
        return hedge_ratio <= 0.1 and absolute_ratio <= 0.05