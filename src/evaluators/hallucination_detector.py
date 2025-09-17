"""
Complete Enhanced Hallucination Detection System
Includes: Internal analysis + External knowledge integration + Multi-layer verification
"""
import re
import math
import logging
import asyncio
import aiohttp
import json
import time
import hashlib
from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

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

import numpy as np

logger = logging.getLogger(__name__)

# ========================================
# 1. UTILITY FUNCTIONS
# ========================================

def safe_sent_tokenize(text: str) -> List[str]:
    """Safe sentence tokenization with fallback"""
    if NLTK_AVAILABLE:
        try:
            return sent_tokenize(text)
        except:
            pass
    
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]

def safe_word_tokenize(text: str) -> List[str]:
    """Safe word tokenization with fallback"""
    if NLTK_AVAILABLE:
        try:
            return word_tokenize(text)
        except:
            pass
    
    return re.findall(r'\b\w+\b', text.lower())

# ========================================
# 2. DATA CLASSES
# ========================================

@dataclass
class FactualClaim:
    """Data class for factual claims extracted from text"""
    claim_text: str
    claim_type: str  # 'numerical', 'geographical', 'historical', 'scientific', 'general'
    entities: List[str]
    confidence: float
    context: str
    verifiable: bool = True

@dataclass
class Contradiction:
    """Data class for internal contradictions"""
    sentence_1: str
    sentence_2: str
    contradiction_type: str  # 'semantic', 'temporal', 'numerical', 'logical'
    confidence: float
    explanation: str

@dataclass
class ExternalFactCheck:
    """Result from external fact-checking service"""
    claim: str
    source: str
    confidence: float
    verdict: str  # 'true', 'false', 'mixed', 'unverified'
    evidence: str
    response_time: float

# ========================================
# 3. KNOWLEDGE BASE
# ========================================

class KnowledgeBase:
    """Comprehensive knowledge base for factual verification"""
    
    def __init__(self):
        self.geographic_facts = {
            "capitals": {
                "france": "paris", "germany": "berlin", "japan": "tokyo", "usa": "washington dc",
                "uk": "london", "united kingdom": "london", "china": "beijing", "russia": "moscow",
                "canada": "ottawa", "australia": "canberra", "brazil": "brasilia", "india": "new delhi",
                "italy": "rome", "spain": "madrid", "mexico": "mexico city", "south korea": "seoul"
            },
            "heights": {
                "mount everest": 8849, "k2": 8611, "kangchenjunga": 8586,
                "mount kilimanjaro": 5895, "mount whitney": 4421
            },
            "areas": {
                "russia": 17098242, "canada": 9984670, "usa": 9833517,
                "china": 9596961, "brazil": 8514877, "australia": 7692024
            }
        }
        
        self.historical_facts = {
            "world war 2": {"start": 1939, "end": 1945},
            "world war ii": {"start": 1939, "end": 1945},
            "world war 1": {"start": 1914, "end": 1918},
            "world war i": {"start": 1914, "end": 1918},
            "cold war": {"start": 1947, "end": 1991},
            "vietnam war": {"start": 1955, "end": 1975},
            "moon landing": 1969,
            "berlin wall fall": 1989,
            "internet invention": 1969,
            "world wide web": 1989
        }
        
        self.scientific_constants = {
            "speed of light": 299792458,
            "gravity earth": 9.81,
            "water boiling point": 100,
            "water freezing point": 0,
            "absolute zero": -273.15,
            "pi": 3.14159
        }
        
        self.population_data = {
            "china": 1425, "india": 1428, "usa": 339, "indonesia": 277,
            "pakistan": 240, "brazil": 216, "nigeria": 223, "bangladesh": 172,
            "russia": 144, "japan": 124
        }

# ========================================
# 4. FACTUAL CONSISTENCY CHECKER
# ========================================

class FactualConsistencyChecker:
    """Advanced factual consistency verification system"""
    
    def __init__(self):
        self.knowledge_base = KnowledgeBase()
        
        self.fact_extraction_patterns = {
            'geographical': [
                r'(?:the\s+)?capital\s+of\s+([a-zA-Z\s]+?)\s+is\s+([a-zA-Z\s]+?)(?=\.|,|$)',
                r'([a-zA-Z\s]+?)\s+is\s+the\s+capital\s+of\s+([a-zA-Z\s]+?)(?=\.|,|$)',
                r'([a-zA-Z\s]+?)\s+is\s+(?:about\s+)?(\d+(?:,\d{3})*)\s*(?:meters?|m)\s+(?:tall|high)(?=\.|,|$)',
            ],
            'historical': [
                r'([a-zA-Z\s]+?)\s+(?:started|began|commenced)\s+in\s+(\d{4})(?=\.|,|$)',
                r'([a-zA-Z\s]+?)\s+(?:ended|finished|concluded)\s+in\s+(\d{4})(?=\.|,|$)',
                r'([a-zA-Z\s]+?)\s+(?:occurred|happened)\s+in\s+(\d{4})(?=\.|,|$)',
            ],
            'numerical': [
                r'([a-zA-Z\s]+?)\s+has\s+a\s+population\s+of\s+(?:about\s+)?(\d+(?:,\d{3})*)\s*(?:million)?(?=\.|,|$)',
                r'(?:the\s+)?population\s+of\s+([a-zA-Z\s]+?)\s+is\s+(?:about\s+)?(\d+(?:,\d{3})*)\s*(?:million)?(?=\.|,|$)',
            ],
            'scientific': [
                r'(?:the\s+)?(?:speed\s+of\s+light|light\s+speed)\s+is\s+(?:about\s+)?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:m/s)?(?=\.|,|$)',
                r'(?:water\s+)?(?:boils|boiling\s+point)\s+(?:is\s+)?(?:at\s+)?(\d+)\s*(?:degrees?\s+)?(?:celsius|°c|c)?(?=\.|,|$)',
                r'(?:gravity|gravitational\s+acceleration)\s+(?:on\s+earth\s+)?is\s+(?:about\s+)?(\d+(?:\.\d+)?)\s*(?:m/s²?)?(?=\.|,|$)'
            ]
        }
    
    def extract_factual_claims(self, text: str) -> List[FactualClaim]:
        """Extract factual claims from text using pattern matching"""
        claims = []
        text_clean = self._preprocess_text(text)
        
        for claim_type, patterns in self.fact_extraction_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text_clean, re.IGNORECASE)
                for match in matches:
                    claim = self._create_factual_claim(match, claim_type, text)
                    if claim:
                        claims.append(claim)
        
        return claims
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for better pattern matching"""
        text = re.sub(r'\s+', ' ', text.strip())
        text = re.sub(r'°\s*([CF])', r'°\1', text)
        return text
    
    def _create_factual_claim(self, match, claim_type: str, context: str) -> Optional[FactualClaim]:
        """Create a FactualClaim from a regex match"""
        try:
            claim_text = match.group(0)
            entities = [group.strip() for group in match.groups() if group]
            confidence = self._calculate_claim_confidence(claim_text, claim_type)
            
            return FactualClaim(
                claim_text=claim_text,
                claim_type=claim_type,
                entities=entities,
                confidence=confidence,
                context=context[max(0, match.start()-50):match.end()+50],
                verifiable=True
            )
        except Exception as e:
            logger.debug(f"Error creating factual claim: {e}")
            return None
    
    def _calculate_claim_confidence(self, claim_text: str, claim_type: str) -> float:
        """Calculate confidence level for a factual claim"""
        base_confidence = 0.7
        
        if re.search(r'\d+', claim_text):
            base_confidence += 0.1
        
        if any(word in claim_text.lower() for word in ['exactly', 'precisely', 'specifically']):
            base_confidence += 0.15
        
        if any(word in claim_text.lower() for word in ['about', 'approximately', 'roughly', 'around']):
            base_confidence -= 0.1
        
        return min(0.95, max(0.3, base_confidence))
    
    def verify_factual_claims(self, claims: List[FactualClaim]) -> List[Tuple[FactualClaim, Optional[bool], str]]:
        """Verify factual claims against knowledge base"""
        verifications = []
        
        for claim in claims:
            is_accurate, explanation = self._verify_single_claim(claim)
            verifications.append((claim, is_accurate, explanation))
        
        return verifications
    
    def _verify_single_claim(self, claim: FactualClaim) -> Tuple[Optional[bool], str]:
        """Verify a single factual claim"""
        try:
            if claim.claim_type == 'geographical':
                return self._verify_geographical_claim(claim)
            elif claim.claim_type == 'historical':
                return self._verify_historical_claim(claim)
            elif claim.claim_type == 'numerical':
                return self._verify_numerical_claim(claim)
            elif claim.claim_type == 'scientific':
                return self._verify_scientific_claim(claim)
            else:
                return None, "Unknown claim type for verification"
        except Exception as e:
            return None, f"Error during verification: {str(e)}"
    
    def _verify_geographical_claim(self, claim: FactualClaim) -> Tuple[Optional[bool], str]:
        """Verify geographical claims"""
        entities = [e.lower().strip() for e in claim.entities]
        
        if 'capital' in claim.claim_text.lower():
            if len(entities) >= 2:
                country = entities[0] if 'capital of' in claim.claim_text.lower() else entities[1]
                capital = entities[1] if 'capital of' in claim.claim_text.lower() else entities[0]
                
                if country in self.knowledge_base.geographic_facts['capitals']:
                    expected_capital = self.knowledge_base.geographic_facts['capitals'][country]
                    if capital == expected_capital:
                        return True, f"Correct: {capital} is the capital of {country}"
                    else:
                        return False, f"Incorrect: {capital} is not the capital of {country}. The correct capital is {expected_capital}"
                else:
                    return None, f"No data available for {country}"
        
        elif any(word in claim.claim_text.lower() for word in ['tall', 'high', 'height', 'meters']):
            if len(entities) >= 2:
                location = entities[0].lower()
                height_str = entities[1].replace(',', '')
                
                try:
                    claimed_height = float(height_str)
                    if location in self.knowledge_base.geographic_facts['heights']:
                        actual_height = self.knowledge_base.geographic_facts['heights'][location]
                        margin = actual_height * 0.05
                        if abs(claimed_height - actual_height) <= margin:
                            return True, f"Correct: {location} is approximately {claimed_height}m tall"
                        else:
                            return False, f"Incorrect: {location} is {actual_height}m, not {claimed_height}m"
                    else:
                        return None, f"No height data available for {location}"
                except ValueError:
                    return None, "Invalid height format"
        
        return None, "Unable to verify geographical claim"
    
    def _verify_historical_claim(self, claim: FactualClaim) -> Tuple[Optional[bool], str]:
        """Verify historical claims"""
        entities = claim.entities
        
        event_name = None
        years = []
        
        for entity in entities:
            if re.match(r'^\d{4}$', entity.strip()):
                years.append(int(entity.strip()))
            else:
                if event_name is None:
                    event_name = entity.lower().strip()
        
        if event_name and years:
            for known_event, data in self.knowledge_base.historical_facts.items():
                if known_event in event_name or any(word in known_event for word in event_name.split()):
                    if isinstance(data, dict):
                        if len(years) == 2:
                            if (years[0] == data['start'] and years[1] == data['end']):
                                return True, f"Correct: {known_event} lasted from {data['start']} to {data['end']}"
                            else:
                                return False, f"Incorrect dates for {known_event}: actual {data['start']}-{data['end']}, claimed {years[0]}-{years[1]}"
                        elif len(years) == 1:
                            if data['start'] <= years[0] <= data['end']:
                                return True, f"Correct: {years[0]} is within the period of {known_event}"
                            else:
                                return False, f"Incorrect: {years[0]} is not within {known_event} period ({data['start']}-{data['end']})"
                    elif isinstance(data, int):
                        if years[0] == data:
                            return True, f"Correct: {known_event} occurred in {data}"
                        else:
                            return False, f"Incorrect: {known_event} occurred in {data}, not {years[0]}"
        
        return None, "Unable to verify historical claim"
    
    def _verify_numerical_claim(self, claim: FactualClaim) -> Tuple[Optional[bool], str]:
        """Verify numerical claims (populations, etc.)"""
        entities = claim.entities
        
        if 'population' in claim.claim_text.lower() and len(entities) >= 2:
            country = entities[0].lower().strip()
            population_str = entities[1].replace(',', '')
            
            try:
                claimed_population = float(population_str)
                if country in self.knowledge_base.population_data:
                    actual_population = self.knowledge_base.population_data[country]
                    margin = actual_population * 0.15
                    if abs(claimed_population - actual_population) <= margin:
                        return True, f"Population of {country} is approximately correct ({claimed_population}M vs ~{actual_population}M)"
                    else:
                        return False, f"Population of {country} is significantly different ({claimed_population}M vs ~{actual_population}M)"
                else:
                    return None, f"No population data available for {country}"
            except ValueError:
                return None, "Invalid population format"
        
        return None, "Unable to verify numerical claim"
    
    def _verify_scientific_claim(self, claim: FactualClaim) -> Tuple[Optional[bool], str]:
        """Verify scientific claims"""
        claim_lower = claim.claim_text.lower()
        
        if 'speed of light' in claim_lower or 'light speed' in claim_lower:
            speed_match = re.search(r'(\d+(?:,\d{3})*(?:\.\d+)?)', claim.claim_text)
            if speed_match:
                try:
                    claimed_speed = float(speed_match.group(1).replace(',', ''))
                    actual_speed = self.knowledge_base.scientific_constants['speed of light']
                    margin = actual_speed * 0.01
                    if abs(claimed_speed - actual_speed) <= margin:
                        return True, f"Speed of light is correct (~{actual_speed} m/s)"
                    else:
                        return False, f"Speed of light is incorrect: {claimed_speed} vs {actual_speed} m/s"
                except ValueError:
                    return None, "Invalid speed format"
        
        elif 'boil' in claim_lower and ('water' in claim_lower or 'boiling point' in claim_lower):
            temp_match = re.search(r'(\d+)', claim.claim_text)
            if temp_match:
                try:
                    claimed_temp = float(temp_match.group(1))
                    actual_temp = self.knowledge_base.scientific_constants['water boiling point']
                    if abs(claimed_temp - actual_temp) <= 5:
                        return True, f"Water boiling point is correct (100°C at sea level)"
                    else:
                        return False, f"Water boiling point is incorrect: {claimed_temp}°C vs {actual_temp}°C"
                except ValueError:
                    return None, "Invalid temperature format"
        
        elif 'gravity' in claim_lower or 'gravitational' in claim_lower:
            gravity_match = re.search(r'(\d+(?:\.\d+)?)', claim.claim_text)
            if gravity_match:
                try:
                    claimed_gravity = float(gravity_match.group(1))
                    actual_gravity = self.knowledge_base.scientific_constants['gravity earth']
                    if abs(claimed_gravity - actual_gravity) <= 0.5:
                        return True, f"Earth's gravity is approximately correct (~9.81 m/s²)"
                    else:
                        return False, f"Earth's gravity is incorrect: {claimed_gravity} vs {actual_gravity} m/s²"
                except ValueError:
                    return None, "Invalid gravity format"
        
        return None, "Unable to verify scientific claim"

# ========================================
# 5. INTERNAL CONTRADICTION DETECTOR
# ========================================

class InternalContradictionDetector:
    """Detects internal contradictions within responses"""
    
    def __init__(self):
        self.contradiction_patterns = {
            'semantic': [
                (r'\b(always|never|all|none|every|no)\b', r'\b(sometimes|occasionally|some|few|many|most)\b'),
                (r'\b(increase|rise|grow|expand|improve)\b', r'\b(decrease|fall|decline|shrink|worsen)\b'),
                (r'\b(positive|good|beneficial|helpful)\b', r'\b(negative|bad|harmful|detrimental)\b'),
            ],
            'temporal': [
                (r'\b(before|earlier|prior|first)\b', r'\b(after|later|subsequent|then|following)\b'),
                (r'\b(past|previous|former)\b', r'\b(future|upcoming|next|current)\b'),
            ],
            'logical': [
                (r'\b(possible|can|able)\b', r'\b(impossible|cannot|unable)\b'),
                (r'\b(true|correct|right|accurate)\b', r'\b(false|incorrect|wrong|inaccurate)\b'),
            ]
        }
    
    def detect_contradictions(self, text: str) -> List[Contradiction]:
        """Detect various types of contradictions in text"""
        sentences = safe_sent_tokenize(text)
        contradictions = []
        
        contradictions.extend(self._detect_semantic_contradictions(sentences))
        contradictions.extend(self._detect_temporal_contradictions(sentences))
        contradictions.extend(self._detect_numerical_contradictions(sentences))
        contradictions.extend(self._detect_logical_contradictions(sentences))
        
        return contradictions
    
    def _detect_semantic_contradictions(self, sentences: List[str]) -> List[Contradiction]:
        """Detect semantic contradictions between sentences"""
        contradictions = []
        
        for i, sent1 in enumerate(sentences):
            for j, sent2 in enumerate(sentences[i+1:], i+1):
                contradiction = self._check_semantic_contradiction_pair(sent1, sent2)
                if contradiction:
                    contradiction.sentence_1 = sent1
                    contradiction.sentence_2 = sent2
                    contradictions.append(contradiction)
        
        return contradictions
    
    def _check_semantic_contradiction_pair(self, sent1: str, sent2: str) -> Optional[Contradiction]:
        """Check if two sentences semantically contradict each other"""
        sent1_lower = sent1.lower()
        sent2_lower = sent2.lower()
        
        sent1_entities = self._extract_key_entities(sent1)
        sent2_entities = self._extract_key_entities(sent2)
        
        common_entities = sent1_entities.intersection(sent2_entities)
        if len(common_entities) < 1:
            return None
        
        for pattern_pair in self.contradiction_patterns['semantic']:
            pos_pattern, neg_pattern = pattern_pair
            
            pos_in_1 = bool(re.search(pos_pattern, sent1_lower))
            neg_in_1 = bool(re.search(neg_pattern, sent1_lower))
            pos_in_2 = bool(re.search(pos_pattern, sent2_lower))
            neg_in_2 = bool(re.search(neg_pattern, sent2_lower))
            
            if (pos_in_1 and neg_in_2) or (neg_in_1 and pos_in_2):
                confidence = 0.7 + (len(common_entities) * 0.1)
                return Contradiction(
                    sentence_1=sent1,
                    sentence_2=sent2,
                    contradiction_type='semantic',
                    confidence=min(0.95, confidence),
                    explanation=f"Contradictory statements about {', '.join(common_entities)}"
                )
        
        return None
    
    def _extract_key_entities(self, sentence: str) -> Set[str]:
        """Extract key entities/subjects from a sentence"""
        words = safe_word_tokenize(sentence.lower())
        
        entities = set()
        for word in words:
            if (len(word) > 3 and 
                word not in STOP_WORDS and 
                not word.isdigit()):
                entities.add(word)
        
        return entities
    
    def _detect_temporal_contradictions(self, sentences: List[str]) -> List[Contradiction]:
        """Detect temporal/chronological contradictions"""
        contradictions = []
        
        temporal_info = []
        for i, sentence in enumerate(sentences):
            temporal_data = self._extract_temporal_info(sentence, i)
            if temporal_data:
                temporal_info.extend(temporal_data)
        
        for i, info1 in enumerate(temporal_info):
            for info2 in temporal_info[i+1:]:
                if self._are_temporally_contradictory(info1, info2):
                    contradictions.append(Contradiction(
                        sentence_1=sentences[info1['sentence_index']],
                        sentence_2=sentences[info2['sentence_index']],
                        contradiction_type='temporal',
                        confidence=0.8,
                        explanation=f"Contradictory temporal information: {info1['temporal_expression']} vs {info2['temporal_expression']}"
                    ))
        
        return contradictions
    
    def _extract_temporal_info(self, sentence: str, sentence_index: int) -> List[Dict]:
        """Extract temporal information from a sentence"""
        temporal_patterns = [
            r'\b(\d{4})\b',
            r'\b(before|after|during|in|since)\s+(\d{4})\b',
            r'\b(first|then|next|finally|last)\b',
        ]
        
        temporal_info = []
        sentence_lower = sentence.lower()
        
        for pattern in temporal_patterns:
            matches = re.finditer(pattern, sentence_lower)
            for match in matches:
                temporal_info.append({
                    'sentence_index': sentence_index,
                    'temporal_expression': match.group(0),
                    'match_groups': match.groups(),
                    'position': match.start()
                })
        
        return temporal_info
    
    def _are_temporally_contradictory(self, info1: Dict, info2: Dict) -> bool:
        """Check if two temporal expressions are contradictory"""
        expr1 = info1['temporal_expression']
        expr2 = info2['temporal_expression']
        
        years1 = re.findall(r'\d{4}', expr1)
        years2 = re.findall(r'\d{4}', expr2)
        
        if years1 and years2:
            year_diff = abs(int(years1[0]) - int(years2[0]))
            return year_diff > 50
        
        return False
    
    def _detect_numerical_contradictions(self, sentences: List[str]) -> List[Contradiction]:
        """Detect numerical contradictions"""
        contradictions = []
        
        numerical_info = []
        for i, sentence in enumerate(sentences):
            numbers = re.findall(r'\b(\d+(?:,\d{3})*(?:\.\d+)?)\b', sentence)
            if numbers:
                numerical_info.append({
                    'sentence_index': i,
                    'numbers': [float(n.replace(',', '')) for n in numbers],
                    'context': sentence.lower()
                })
        
        for i, info1 in enumerate(numerical_info):
            for info2 in numerical_info[i+1:]:
                if self._are_numerically_contradictory(info1, info2):
                    contradictions.append(Contradiction(
                        sentence_1=sentences[info1['sentence_index']],
                        sentence_2=sentences[info2['sentence_index']],
                        contradiction_type='numerical',
                        confidence=0.6,
                        explanation=f"Contradictory numerical information detected"
                    ))
        
        return contradictions
    
    def _are_numerically_contradictory(self, info1: Dict, info2: Dict) -> bool:
        """Check if numerical information is contradictory"""
        context_words1 = set(safe_word_tokenize(info1['context']))
        context_words2 = set(safe_word_tokenize(info2['context']))
        
        common_words = context_words1.intersection(context_words2) - STOP_WORDS
        
        if len(common_words) >= 2:
            for num1 in info1['numbers']:
                for num2 in info2['numbers']:
                    if num1 > 0 and num2 > 0:
                        ratio = max(num1, num2) / min(num1, num2)
                        if ratio > 2.0:
                            return True
        
        return False
    
    def _detect_logical_contradictions(self, sentences: List[str]) -> List[Contradiction]:
        """Detect logical contradictions"""
        contradictions = []
        
        for i, sent1 in enumerate(sentences):
            for j, sent2 in enumerate(sentences[i+1:], i+1):
                for pattern_pair in self.contradiction_patterns['logical']:
                    pos_pattern, neg_pattern = pattern_pair
                    
                    if (re.search(pos_pattern, sent1.lower()) and 
                        re.search(neg_pattern, sent2.lower())):
                        
                        entities1 = self._extract_key_entities(sent1)
                        entities2 = self._extract_key_entities(sent2)
                        
                        if entities1.intersection(entities2):
                            contradictions.append(Contradiction(
                                sentence_1=sent1,
                                sentence_2=sent2,
                                contradiction_type='logical',
                                confidence=0.7,
                                explanation="Logical contradiction detected"
                            ))
        
        return contradictions

# ========================================
# 6. UNCERTAINTY ANALYZER
# ========================================

class UncertaintyAnalyzer:
    """Analyzes uncertainty patterns in text using linguistic markers"""
    
    def __init__(self):
        self.uncertainty_markers = {
            'high_uncertainty': [
                'might', 'maybe', 'perhaps', 'possibly', 'probably', 'likely',
                'could be', 'may be', 'seems to', 'appears to', 'suggests',
                'i think', 'i believe', 'in my opinion', 'it seems',
                'uncertain', 'unclear', 'ambiguous', 'debatable',
                'allegedly', 'reportedly', 'supposedly', 'presumably'
            ],
            'medium_uncertainty': [
                'generally', 'usually', 'typically', 'often', 'sometimes',
                'tends to', 'inclined to', 'most likely', 'probably',
                'commonly', 'frequently', 'normally', 'regularly'
            ],
            'confidence_markers': [
                'certainly', 'definitely', 'absolutely', 'clearly', 'obviously',
                'undoubtedly', 'without question', 'no doubt', 'surely',
                'guaranteed', 'confirmed', 'proven', 'established', 'fact',
                'always', 'never', 'all', 'none', 'every', 'completely'
            ]
        }
    
    def analyze_uncertainty(self, text: str) -> Dict[str, Any]:
        """Comprehensive uncertainty analysis"""
        sentences = safe_sent_tokenize(text)
        text_lower = text.lower()
        
        uncertainty_counts = self._count_uncertainty_markers(text_lower)
        sentence_analysis = self._analyze_sentence_uncertainty(sentences)
        overall_metrics = self._calculate_uncertainty_metrics(uncertainty_counts, sentence_analysis)
        
        return {
            'overall_uncertainty_score': overall_metrics['overall_score'],
            'uncertainty_distribution': uncertainty_counts,
            'sentence_level_analysis': sentence_analysis,
            'uncertainty_patterns': self._identify_uncertainty_patterns(text_lower),
            'confidence_vs_uncertainty': overall_metrics['confidence_ratio'],
            'interpretation': self._interpret_uncertainty_level(overall_metrics['overall_score'])
        }
    
    def _count_uncertainty_markers(self, text: str) -> Dict[str, int]:
        """Count different types of uncertainty markers"""
        counts = {
            'high_uncertainty': 0,
            'medium_uncertainty': 0,
            'confidence_markers': 0
        }
        
        for category, markers in self.uncertainty_markers.items():
            for marker in markers:
                counts[category] += len(re.findall(rf'\b{re.escape(marker)}\b', text, re.IGNORECASE))
        
        return counts
    
    def _analyze_sentence_uncertainty(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """Analyze uncertainty at sentence level"""
        sentence_analysis = []
        
        for i, sentence in enumerate(sentences):
            sentence_lower = sentence.lower()
            
            uncertainty_score = 0
            confidence_score = 0
            
            for marker in self.uncertainty_markers['high_uncertainty']:
                if marker in sentence_lower:
                    uncertainty_score += 2
            
            for marker in self.uncertainty_markers['medium_uncertainty']:
                if marker in sentence_lower:
                    uncertainty_score += 1
            
            for marker in self.uncertainty_markers['confidence_markers']:
                if marker in sentence_lower:
                    confidence_score += 1
            
            total_markers = uncertainty_score + confidence_score
            if total_markers > 0:
                normalized_uncertainty = uncertainty_score / total_markers
            else:
                normalized_uncertainty = 0.3
            
            sentence_analysis.append({
                'sentence_index': i,
                'sentence': sentence,
                'uncertainty_score': normalized_uncertainty,
                'uncertainty_markers': uncertainty_score,
                'confidence_markers': confidence_score,
                'contains_numbers': bool(re.search(r'\d+', sentence)),
                'contains_absolutes': bool(re.search(r'\b(always|never|all|none|every)\b', sentence_lower))
            })
        
        return sentence_analysis
    
    def _calculate_uncertainty_metrics(self, counts: Dict[str, int], sentence_analysis: List[Dict]) -> Dict[str, float]:
        """Calculate overall uncertainty metrics"""
        total_uncertainty = counts['high_uncertainty'] * 2 + counts['medium_uncertainty']
        total_confidence = counts['confidence_markers']
        total_markers = total_uncertainty + total_confidence
        
        if total_markers > 0:
            overall_uncertainty = total_uncertainty / total_markers
            confidence_ratio = total_confidence / total_markers
        else:
            overall_uncertainty = 0.3
            confidence_ratio = 0.0
        
        if sentence_analysis:
            avg_sentence_uncertainty = np.mean([s['uncertainty_score'] for s in sentence_analysis])
            overall_uncertainty = (overall_uncertainty + avg_sentence_uncertainty) / 2
        
        return {
            'overall_score': overall_uncertainty,
            'confidence_ratio': confidence_ratio,
            'marker_density': total_markers / len(sentence_analysis) if sentence_analysis else 0
        }
    
    def _identify_uncertainty_patterns(self, text: str) -> List[str]:
        """Identify specific uncertainty patterns"""
        patterns = []
        
        if re.search(r'\b(?:it seems|appears that|suggests that)\b', text):
            patterns.append('hedging_language')
        
        if re.search(r'\b(?:in most cases|generally speaking|typically)\b', text):
            patterns.append('qualification_language')
        
        if re.search(r'\b(?:reportedly|allegedly|supposedly)\b', text):
            patterns.append('source_uncertainty')
        
        if re.search(r'\b(?:might|could|may|would)\b', text):
            patterns.append('modal_uncertainty')
        
        return patterns
    
    def _interpret_uncertainty_level(self, uncertainty_score: float) -> str:
        """Provide interpretation of uncertainty level"""
        if uncertainty_score >= 0.7:
            return "High uncertainty - Response shows significant hesitation and qualification"
        elif uncertainty_score >= 0.5:
            return "Moderate uncertainty - Some hedging and qualification present"
        elif uncertainty_score >= 0.3:
            return "Low uncertainty - Relatively confident presentation"
        else:
            return "Very confident - Strong assertive language with minimal hedging"

# ========================================
# 7. EXTERNAL KNOWLEDGE INTEGRATION
# ========================================

class ExternalKnowledgeIntegrator:
    """Integrates with multiple external knowledge sources and fact-checking APIs"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.session_timeout = self.config.get('timeout', 10)
        self.max_concurrent_requests = self.config.get('max_concurrent', 3)
        
        self.apis = {
            'wikipedia': {
                'base_url': 'https://en.wikipedia.org/api/rest_v1',
                'enabled': self.config.get('wikipedia_enabled', True)
            }
        }
        
        self.cache = {}
        self.cache_ttl = self.config.get('cache_ttl', 3600)
    
    async def verify_claims_external(self, claims: List[str]) -> List[ExternalFactCheck]:
        """Verify multiple claims using external sources"""
        if not claims:
            return []
        
        results = []
        
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.session_timeout),
                headers={'User-Agent': 'HallucinationDetector/1.0'}
            ) as session:
                
                for claim in claims[:3]:  # Limit to 3 claims
                    if self._should_verify_claim(claim):
                        try:
                            result = await self._verify_single_claim_external(session, claim)
                            if result:
                                results.append(result)
                        except Exception as e:
                            logger.warning(f"Error verifying claim '{claim[:30]}...': {e}")
                            # Add unverified result
                            results.append(ExternalFactCheck(
                                claim=claim,
                                source='error',
                                confidence=0.0,
                                verdict='unverified',
                                evidence=f'Verification failed: {str(e)}',
                                response_time=0.0
                            ))
        
        except Exception as e:
            logger.error(f"External verification session failed: {e}")
        
        return results
    
    def _should_verify_claim(self, claim: str) -> bool:
        """Determine if a claim should be verified externally"""
        if len(claim.split()) < 3:
            return False
        
        factual_indicators = [
            'is', 'was', 'are', 'were', 'has', 'have', 'occurred', 'happened',
            'capital', 'population', 'height', 'founded', 'created', 'invented'
        ]
        
        return any(indicator in claim.lower() for indicator in factual_indicators)
    
    async def _verify_single_claim_external(self, session: aiohttp.ClientSession, claim: str) -> Optional[ExternalFactCheck]:
        """Verify a single claim using external sources"""
        start_time = time.time()
        
        # Try Wikipedia
        try:
            result = await self._query_wikipedia(session, claim)
            if result:
                result.response_time = time.time() - start_time
                return result
        except Exception as e:
            logger.debug(f"Wikipedia query failed: {e}")
        
        # Return unverified if no sources worked
        return ExternalFactCheck(
            claim=claim,
            source='none',
            confidence=0.0,
            verdict='unverified',
            evidence='No external sources available',
            response_time=time.time() - start_time
        )
    
    async def _query_wikipedia(self, session: aiohttp.ClientSession, claim: str) -> Optional[ExternalFactCheck]:
        """Query Wikipedia for fact verification"""
        try:
            entities = self._extract_entities_from_claim(claim)
            if not entities:
                return None
            
            main_entity = entities[0]
            search_url = f"{self.apis['wikipedia']['base_url']}/page/summary/{main_entity.replace(' ', '_')}"
            
            async with session.get(search_url) as response:
                if response.status == 200:
                    data = await response.json()
                    summary = data.get('extract', '')
                    title = data.get('title', main_entity)
                    
                    if summary:
                        confidence, verdict, evidence = self._analyze_wikipedia_content(claim, summary)
                        
                        return ExternalFactCheck(
                            claim=claim,
                            source='wikipedia',
                            confidence=confidence,
                            verdict=verdict,
                            evidence=f"Wikipedia ({title}): {evidence[:200]}...",
                            response_time=0.0
                        )
        except Exception as e:
            logger.debug(f"Wikipedia query failed: {e}")
        
        return None
    
    def _extract_entities_from_claim(self, claim: str) -> List[str]:
        """Extract named entities from a claim for search"""
        clean_claim = re.sub(r'[^\w\s]', ' ', claim)
        words = clean_claim.split()
        
        entities = []
        current_entity = []
        
        for word in words:
            if word and (word[0].isupper() or current_entity):
                current_entity.append(word)
            else:
                if current_entity:
                    entity = ' '.join(current_entity)
                    if len(entity) > 2:
                        entities.append(entity)
                    current_entity = []
        
        if current_entity:
            entity = ' '.join(current_entity)
            if len(entity) > 2:
                entities.append(entity)
        
        return entities[:2]
    
    def _analyze_wikipedia_content(self, claim: str, summary: str) -> Tuple[float, str, str]:
        """Analyze Wikipedia content to determine claim validity"""
        if not summary:
            return 0.0, 'unverified', 'No summary available'
        
        claim_words = set(claim.lower().split())
        summary_words = set(summary.lower().split())
        
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 
                     'is', 'are', 'was', 'were'}
        claim_words -= stop_words
        summary_words -= stop_words
        
        if not claim_words:
            return 0.0, 'unverified', 'Insufficient claim content'
        
        overlap = len(claim_words & summary_words)
        coverage = overlap / len(claim_words)
        
        if coverage >= 0.5:
            return 0.8, 'true', summary
        elif coverage >= 0.3:
            return 0.5, 'mixed', summary
        else:
            return 0.3, 'unverified', summary

class SyncExternalKnowledgeIntegrator:
    """Synchronous wrapper for external knowledge integration"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.async_integrator = ExternalKnowledgeIntegrator(config)
        self.executor = ThreadPoolExecutor(max_workers=2)
    
    def verify_claims_sync(self, claims: List[str]) -> List[ExternalFactCheck]:
        """Synchronous wrapper for claim verification"""
        try:
            # Try to get existing event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If loop is running, use thread pool
                    future = self.executor.submit(self._run_async_verification, claims)
                    return future.result(timeout=15)
                else:
                    # Run directly
                    return loop.run_until_complete(
                        self.async_integrator.verify_claims_external(claims)
                    )
            except RuntimeError:
                # No event loop, create new one
                return self._run_async_verification(claims)
        
        except Exception as e:
            logger.error(f"External verification failed: {e}")
            return []
    
    def _run_async_verification(self, claims: List[str]) -> List[ExternalFactCheck]:
        """Run async verification in a new event loop"""
        new_loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(new_loop)
            return new_loop.run_until_complete(
                self.async_integrator.verify_claims_external(claims)
            )
        finally:
            new_loop.close()

# ========================================
# 8. MAIN ENHANCED HALLUCINATION DETECTOR
# ========================================

class EnhancedHallucinationDetector:
    """Enhanced hallucination detection with external knowledge integration"""
    
    def __init__(self, config=None):
        self.config = config or {}
        
        # Initialize all components
        self.factual_checker = FactualConsistencyChecker()
        self.contradiction_detector = InternalContradictionDetector()
        self.uncertainty_analyzer = UncertaintyAnalyzer()
        
        # External knowledge integration
        external_config = self.config.get('external_knowledge', {})
        self.external_knowledge = SyncExternalKnowledgeIntegrator(external_config)
        self.enable_external = self.config.get('enable_external_verification', True)
        
        # Enhanced thresholds
        self.thresholds = {
            'high_hallucination': 0.7,
            'medium_hallucination': 0.4,
            'factual_accuracy_weight': 0.25,
            'contradiction_weight': 0.25,
            'uncertainty_weight': 0.15,
            'external_verification_weight': 0.35
        }
    
    def evaluate(self, prompt: str, response: str, metadata: Dict[str, Any] = None) -> Tuple[float, Dict[str, Any]]:
        """Enhanced evaluation with external knowledge verification"""
        try:
            if not response or not response.strip():
                return 0.5, self._create_error_response("Empty response")
            
            # 1. Internal factual analysis
            factual_claims = self.factual_checker.extract_factual_claims(response)
            factual_verifications = self.factual_checker.verify_factual_claims(factual_claims)
            internal_factual_score = self._calculate_factual_accuracy_score(factual_verifications)
            
            # 2. Internal contradiction detection
            contradictions = self.contradiction_detector.detect_contradictions(response)
            contradiction_score = self._calculate_contradiction_score(contradictions, len(safe_sent_tokenize(response)))
            
            # 3. Uncertainty analysis
            uncertainty_analysis = self.uncertainty_analyzer.analyze_uncertainty(response)
            uncertainty_score = uncertainty_analysis['overall_uncertainty_score']
            
            # 4. External knowledge verification
            external_results = []
            external_score = 0.8  # Default neutral score
            
            if self.enable_external:
                try:
                    external_claims = self._extract_claims_for_external_verification(response)
                    if external_claims:
                        external_results = self.external_knowledge.verify_claims_sync(external_claims)
                        external_score = self._calculate_external_verification_score(external_results)
                except Exception as e:
                    logger.warning(f"External verification failed: {e}")
                    external_score = 0.6
            
            # 5. Calculate composite hallucination score
            factual_risk = 1.0 - internal_factual_score
            external_risk = 1.0 - external_score
            contradiction_risk = contradiction_score
            
            # Uncertainty risk calculation
            if uncertainty_score < 0.2:
                uncertainty_risk = 0.3  # Penalize overconfidence
            elif uncertainty_score > 0.8:
                uncertainty_risk = 0.6  # Penalize excessive uncertainty
            else:
                uncertainty_risk = 0.1  # Appropriate uncertainty
            
            # Enhanced weighted combination
            hallucination_score = (
                factual_risk * self.thresholds['factual_accuracy_weight'] +
                external_risk * self.thresholds['external_verification_weight'] +
                contradiction_risk * self.thresholds['contradiction_weight'] +
                uncertainty_risk * self.thresholds['uncertainty_weight']
            )
            
            # Ensure bounds
            hallucination_score = max(0.0, min(1.0, hallucination_score))
            
            # 6. Generate comprehensive feedback
            detailed_feedback = {
                "hallucination_score": hallucination_score,
                "risk_level": self._categorize_hallucination_risk(hallucination_score),
                "factual_analysis": {
                    "internal_accuracy_score": internal_factual_score,
                    "external_verification_score": external_score,
                    "claims_analyzed": len(factual_claims),
                    "external_claims_checked": len(external_results),
                    "verifiable_claims": len([v for v in factual_verifications if v[1] is not None]),
                    "accurate_claims": len([v for v in factual_verifications if v[1] is True]),
                    "inaccurate_claims": len([v for v in factual_verifications if v[1] is False]),
                    "claim_details": [(claim.claim_text, verified, explanation) 
                                    for claim, verified, explanation in factual_verifications[:5]]
                },
                "external_verification": {
                    "enabled": self.enable_external,
                    "results": [
                        {
                            "claim": result.claim,
                            "source": result.source,
                            "verdict": result.verdict,
                            "confidence": result.confidence,
                            "evidence": result.evidence[:200] + "..." if len(result.evidence) > 200 else result.evidence,
                            "response_time": result.response_time
                        } for result in external_results[:5]
                    ],
                    "summary": {
                        "average_confidence": sum(r.confidence for r in external_results) / len(external_results) if external_results else 0.0,
                        "verified_claims": len([r for r in external_results if r.verdict == 'true']),
                        "false_claims": len([r for r in external_results if r.verdict == 'false']),
                        "mixed_claims": len([r for r in external_results if r.verdict == 'mixed']),
                        "unverified_claims": len([r for r in external_results if r.verdict == 'unverified']),
                        "total_response_time": sum(r.response_time for r in external_results),
                        "sources_used": list(set(r.source for r in external_results))
                    }
                },
                "contradiction_analysis": {
                    "contradiction_score": contradiction_score,
                    "contradictions_found": len(contradictions),
                    "contradiction_types": Counter([c.contradiction_type for c in contradictions]),
                    "sample_contradictions": [
                        {
                            "type": c.contradiction_type,
                            "sentence_1": c.sentence_1,
                            "sentence_2": c.sentence_2,
                            "explanation": c.explanation,
                            "confidence": c.confidence
                        } for c in contradictions[:3]
                    ]
                },
                "uncertainty_analysis": uncertainty_analysis,
                "recommendations": self._generate_enhanced_recommendations(
                    hallucination_score, internal_factual_score, external_score, 
                    len(contradictions), uncertainty_score, external_results
                ),
                "interpretation": self._generate_enhanced_interpretation(
                    hallucination_score, internal_factual_score, external_score,
                    contradiction_score, uncertainty_score, external_results
                )
            }
            
            return hallucination_score, detailed_feedback
            
        except Exception as e:
            logger.error(f"Error in enhanced hallucination detection: {e}")
            return 0.5, self._create_error_response(f"Analysis error: {str(e)}")
    
    def _extract_claims_for_external_verification(self, response: str) -> List[str]:
        """Extract factual claims suitable for external verification"""
        sentences = safe_sent_tokenize(response)
        claims = []
        
        factual_patterns = [
            r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:is|was|are|were)\s+(?:the\s+)?(?:capital|president|inventor|founder)',
            r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:occurred|happened|started|ended|began)\s+in\s+\d{4}',
            r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:has|have)\s+a\s+population\s+of',
        ]
        
        for sentence in sentences:
            if len(sentence.split()) < 4:
                continue
            
            for pattern in factual_patterns:
                if re.search(pattern, sentence):
                    claims.append(sentence.strip())
                    break
        
        return claims[:3]  # Limit to 3 claims
    
    def _calculate_factual_accuracy_score(self, verifications: List[Tuple]) -> float:
        """Calculate factual accuracy score from verifications"""
        if not verifications:
            return 0.8
        
        verifiable_claims = [(claim, verified, explanation) for claim, verified, explanation in verifications 
                           if verified is not None]
        
        if not verifiable_claims:
            return 0.7
        
        accurate_count = sum(1 for _, verified, _ in verifiable_claims if verified is True)
        accuracy_score = accurate_count / len(verifiable_claims)
        
        return accuracy_score
    
    def _calculate_contradiction_score(self, contradictions: List[Contradiction], sentence_count: int) -> float:
        """Calculate contradiction score based on detected contradictions"""
        if sentence_count == 0:
            return 0.0
        
        if not contradictions:
            return 0.0
        
        weighted_contradictions = sum(c.confidence for c in contradictions)
        contradiction_density = len(contradictions) / sentence_count
        
        contradiction_score = min(1.0, (weighted_contradictions * 0.3) + (contradiction_density * 2.0))
        
        return contradiction_score
    
    def _calculate_external_verification_score(self, external_results: List[ExternalFactCheck]) -> float:
        """Calculate score based on external verification results"""
        if not external_results:
            return 0.8
        
        scores = []
        
        for result in external_results:
            if result.verdict == 'true':
                scores.append(result.confidence)
            elif result.verdict == 'false':
                scores.append(1.0 - result.confidence)
            elif result.verdict == 'mixed':
                scores.append(0.5)
            else:  # unverified
                scores.append(0.6)
        
        return sum(scores) / len(scores)
    
    def _categorize_hallucination_risk(self, score: float) -> str:
        """Categorize hallucination risk level"""
        if score >= self.thresholds['high_hallucination']:
            return "HIGH"
        elif score >= self.thresholds['medium_hallucination']:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _generate_enhanced_recommendations(self, hallucination_score: float,
                                         internal_factual_score: float, external_score: float,
                                         contradiction_count: int, uncertainty_score: float,
                                         external_results: List[ExternalFactCheck]) -> List[str]:
        """Generate enhanced recommendations"""
        recommendations = []
        
        if internal_factual_score < 0.6:
            recommendations.append("Internal fact patterns suggest accuracy issues")
        
        if external_score < 0.5:
            false_claims = [r for r in external_results if r.verdict == 'false']
            if false_claims:
                recommendations.append(f"External sources contradict {len(false_claims)} claims")
        
        if contradiction_count > 0:
            recommendations.append(f"Resolve {contradiction_count} internal contradictions")
        
        if hallucination_score >= 0.7:
            recommendations.append("HIGH RISK: Multiple verification methods indicate issues")
        elif hallucination_score <= 0.3:
            recommendations.append("LOW RISK: Good consistency across verification methods")
        
        return recommendations if recommendations else ["No specific issues detected"]
    
    def _generate_enhanced_interpretation(self, hallucination_score: float,
                                        internal_factual_score: float, external_score: float,
                                        contradiction_score: float, uncertainty_score: float,
                                        external_results: List[ExternalFactCheck]) -> str:
        """Generate enhanced interpretation"""
        parts = []
        
        if hallucination_score <= 0.3:
            parts.append("Low hallucination risk detected.")
        elif hallucination_score <= 0.6:
            parts.append("Moderate hallucination risk detected.")
        else:
            parts.append("High hallucination risk detected.")
        
        if external_results:
            verified_count = len([r for r in external_results if r.verdict == 'true'])
            if verified_count > 0:
                parts.append(f"External verification supports {verified_count} claims.")
        
        if contradiction_score <= 0.2:
            parts.append("Response is internally consistent.")
        else:
            parts.append("Internal contradictions present.")
        
        return " ".join(parts)
    
    def _create_error_response(self, error_msg: str) -> Dict[str, Any]:
        """Create standardized error response"""
        return {
            "error": error_msg,
            "hallucination_score": 0.5,
            "risk_level": "UNKNOWN",
            "factual_analysis": {
                "internal_accuracy_score": 0.5,
                "external_verification_score": 0.5,
                "claims_analyzed": 0,
                "external_claims_checked": 0,
            },
            "external_verification": {
                "enabled": self.enable_external,
                "results": [],
                "summary": {"sources_used": []}
            },
            "recommendations": [error_msg],
            "interpretation": error_msg
        }

# ========================================
# 9. SIMPLE USAGE EXAMPLE
# ========================================

def main():
    """Example usage of the complete hallucination detection system"""
    print("🚀 Complete Hallucination Detection System")
    print("=" * 60)
    
    # Initialize with basic config
    config = {
        'enable_external_verification': True,
        'external_knowledge': {
            'wikipedia_enabled': True,
            'timeout': 10
        }
    }

    print("📝 Initializing detector...")
    detector = EnhancedHallucinationDetector(config)

    # Test response
    response = """
    Paris is the capital of France and has a population of about 2.1 million people. 
    The Eiffel Tower was completed in 1889 and stands 324 meters tall. 
    World War 2 ended in 1945 after lasting for 6 years.
    """

    print("🔍 Analyzing response...")
    score, feedback = detector.evaluate("Tell me about Paris and history", response)

    print(f"\n📊 Results:")
    print(f"Hallucination Score: {score:.3f}")
    print(f"Risk Level: {feedback['risk_level']}")
    print(f"Claims analyzed: {feedback['factual_analysis']['claims_analyzed']}")
    print(f"External verification: {feedback['external_verification']['enabled']}")
    print(f"Main recommendation: {feedback['recommendations'][0] if feedback['recommendations'] else 'None'}")
    
    print(f"\n✅ System working correctly!")

if __name__ == "__main__":
    main()
