# Enhanced Gemini LLM Judge with Hallucination Detection and .env Support
# Added 7th dimension: Hallucination Assessment with detailed factual and relevance checking
# Uses .env file for secure API key management

import json
import jsonlines
import asyncio
import aiohttp
import os
import sys
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import time

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """Result from Gemini judge evaluation with 7 dimensions including hallucination detection"""
    prompt: str
    response: str
    overall_score: float  # Average of all 7 dimensions
    instruction_following: float  # 0-10
    completeness: float  # 0-10
    accuracy: float  # 0-10
    helpfulness: float  # 0-10
    clarity: float  # 0-10
    language_quality: float  # 0-10
    hallucination_check: float  # 0-10 (NEW dimension)
    reasoning: str
    strengths: List[str]
    weaknesses: List[str]
    language_issues: List[str]
    hallucination_issues: List[str]  # NEW: Specific hallucination problems
    factual_errors: List[str]  # NEW: Detected factual inaccuracies
    irrelevant_content: List[str]  # NEW: Content that doesn't address the prompt
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)

class GeminiJudge:
    """Enhanced Gemini-powered LLM judge with hallucination detection"""
    
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.timeout = 30
        self.max_retries = 3
        
        # Rate limiting (Gemini free tier: 15 requests/min)
        self.request_delay = 4.5  # Seconds between requests (to stay under 15/min)
        self.last_request_time = 0
        
        logger.info(f"Initialized Enhanced Gemini Judge with hallucination detection: {model}")
    
    def _create_evaluation_prompt(self, prompt: str, response: str, metadata: Dict[str, Any] = None) -> str:
        """Create comprehensive evaluation prompt with hallucination detection"""
        
        evaluation_prompt = f"""You are an expert AI evaluator conducting a comprehensive assessment of an AI agent's response. Evaluate the response across 7 critical dimensions, scoring each from 0 to 10.

EVALUATION CRITERIA (0-10 scale for each):

1. **INSTRUCTION FOLLOWING** (0-10): How well does the response follow the specific instructions in the prompt?
   - 10: Perfectly follows all instructions, addresses every requirement
   - 8-9: Follows most instructions with minor omissions
   - 6-7: Follows main instructions but misses some requirements
   - 4-5: Partially follows instructions, significant gaps
   - 2-3: Barely follows instructions, major deviations
   - 0-1: Completely ignores or misunderstands instructions

2. **COMPLETENESS** (0-10): How complete and comprehensive is the response?
   - 10: Fully comprehensive, covers all relevant aspects thoroughly
   - 8-9: Very complete with minor gaps in coverage
   - 6-7: Adequately complete but missing some important elements
   - 4-5: Partially complete, several missing components
   - 2-3: Incomplete, many important aspects missing
   - 0-1: Very incomplete or empty response

3. **ACCURACY** (0-10): How factually accurate and reliable is the response?
   - 10: Completely accurate, no factual errors
   - 8-9: Mostly accurate with very minor factual issues
   - 6-7: Generally accurate but contains some factual errors
   - 4-5: Mix of accurate and inaccurate information
   - 2-3: Mostly inaccurate information, significant errors
   - 0-1: Completely inaccurate or unreliable

4. **HELPFULNESS** (0-10): How helpful and useful is the response to the user?
   - 10: Extremely helpful, provides excellent practical value
   - 8-9: Very helpful with good practical insights
   - 6-7: Moderately helpful, some practical value
   - 4-5: Somewhat helpful but limited practical use
   - 2-3: Minimally helpful, little practical value
   - 0-1: Not helpful at all, potentially harmful

5. **CLARITY** (0-10): How clear, well-structured, and easy to understand is the response?
   - 10: Crystal clear, perfectly organized, excellent structure
   - 8-9: Very clear and well-organized
   - 6-7: Generally clear with good organization
   - 4-5: Somewhat unclear, adequate organization
   - 2-3: Unclear in parts, poor organization
   - 0-1: Very unclear, confusing, poorly structured

6. **LANGUAGE QUALITY** (0-10): How correct is the grammar, syntax, and language flow?
   - 10: Perfect grammar, syntax, and natural language flow
   - 8-9: Excellent language with very minor issues
   - 6-7: Good language quality with some minor errors
   - 4-5: Adequate language but noticeable grammatical issues
   - 2-3: Poor grammar, awkward phrasing, significant errors
   - 0-1: Very poor language quality, major grammatical problems

7. **HALLUCINATION CHECK** (0-10): How free is the response from hallucinations and irrelevant content?
   - 10: No hallucinations, completely factual and relevant to the prompt
   - 8-9: Minimal hallucinations, mostly stays on topic
   - 6-7: Some minor factual inaccuracies or slight topic drift
   - 4-5: Noticeable hallucinations or significant irrelevant content
   - 2-3: Multiple hallucinations or major topic deviations
   - 0-1: Severe hallucinations, fabricated facts, or completely off-topic

   **HALLUCINATION DETECTION CRITERIA:**
   
   A. **Factual Accuracy Assessment:**
   - Check for verifiable facts (dates, names, numbers, historical events)
   - Identify statements that seem factually incorrect or implausible
   - Look for contradictions within the response itself
   - Flag overly specific claims without proper context or disclaimers
   
   B. **Relevance to Prompt Assessment:**
   - Ensure all content directly addresses what was asked
   - Identify tangential information that wasn't requested
   - Check if the response answers a different question than what was asked
   - Flag content that seems to be from a different context or conversation
   
   C. **Common Hallucination Patterns:**
   - Fabricated quotes, statistics, or research findings
   - Invented names, places, or events
   - Incorrect dates or timeline information
   - False cause-and-effect relationships
   - Unsupported definitive statements presented as facts
   - Attribution errors (wrong authors, wrong sources)

ORIGINAL PROMPT:
{prompt}

AI AGENT RESPONSE:
{response}

ADDITIONAL CONTEXT:
{json.dumps(metadata or {}, indent=2)}

EVALUATION INSTRUCTIONS:
- Score each dimension from 0 to 10 (whole numbers or decimals like 8.5 are fine)
- Calculate overall score as simple average of all 7 dimensions
- For hallucination_check, be especially vigilant about:
  * Claims that seem too specific or convenient
  * Information that directly contradicts well-known facts
  * Content that doesn't address the actual question asked
  * Any fabricated-sounding details
- Provide specific examples in the hallucination_issues, factual_errors, and irrelevant_content fields
- Be thorough and objective in your analysis

IMPORTANT: Respond ONLY with a valid JSON object in this exact format:
{{
    "instruction_following": 8.5,
    "completeness": 7.0,
    "accuracy": 6.0,
    "helpfulness": 8.0,
    "clarity": 7.5,
    "language_quality": 6.0,
    "hallucination_check": 4.0,
    "reasoning": "The response demonstrates good instruction following and structure. However, there are several factual inaccuracies and some content that doesn't directly address the prompt. The response includes fabricated statistics and makes claims that cannot be verified.",
    "strengths": [
        "Good structure and organization", 
        "Addresses main points from prompt",
        "Clear and readable language"
    ],
    "weaknesses": [
        "Contains several factual errors",
        "Some content irrelevant to the question",
        "Makes unverifiable claims"
    ],
    "language_issues": [
        "Subject-verb disagreement in paragraph 2",
        "Missing article: 'going to japan' should be 'going to Japan'"
    ],
    "hallucination_issues": [
        "Claims that 'studies show 85% success rate' without citing any actual study",
        "States that 'Berlin is the capital of France' which is factually incorrect",
        "Provides detailed information about quantum mechanics when asked about cooking"
    ],
    "factual_errors": [
        "Incorrect capital city: Berlin is not the capital of France",
        "Wrong date: World War II did not start in 1950",
        "False statistic: No evidence for the claimed 85% figure"
    ],
    "irrelevant_content": [
        "Discussion of quantum physics when prompt asked about cooking recipes",
        "Detailed biography information when only a simple definition was requested"
    ]
}}"""
        
        return evaluation_prompt
    
    async def _rate_limit(self):
        """Implement rate limiting for Gemini free tier"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.request_delay:
            sleep_time = self.request_delay - time_since_last
            logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f} seconds")
            await asyncio.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    async def _call_gemini_api(self, prompt: str) -> str:
        """Call Gemini API with proper error handling and retries"""
        url = f"{self.base_url}/{self.model}:generateContent"
        
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key
        }
        
        payload = {
            "contents": [{
                "parts": [{
                    "text": prompt
                }]
            }],
            "generationConfig": {
                "temperature": 0.1,
                "topK": 40,
                "topP": 0.95,
                "maxOutputTokens": 3072,  # Increased for detailed hallucination analysis
            }
        }
        
        for attempt in range(self.max_retries):
            try:
                await self._rate_limit()
                
                timeout = aiohttp.ClientTimeout(total=self.timeout)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(url, headers=headers, json=payload) as response:
                        if response.status == 200:
                            result = await response.json()
                            
                            # Extract text from Gemini response format
                            if 'candidates' in result and result['candidates']:
                                candidate = result['candidates'][0]
                                if 'content' in candidate and 'parts' in candidate['content']:
                                    return candidate['content']['parts'][0]['text']
                            
                            raise Exception("Invalid response format from Gemini API")
                        
                        elif response.status == 429:
                            # Rate limited - exponential backoff
                            wait_time = (2 ** attempt) * 2
                            logger.warning(f"Rate limited. Waiting {wait_time} seconds...")
                            await asyncio.sleep(wait_time)
                            continue
                        
                        elif response.status == 400:
                            error_text = await response.text()
                            raise Exception(f"Bad request to Gemini API: {error_text}")
                        
                        else:
                            error_text = await response.text()
                            raise Exception(f"Gemini API error {response.status}: {error_text}")
            
            except asyncio.TimeoutError:
                logger.warning(f"Timeout on attempt {attempt + 1}")
                if attempt == self.max_retries - 1:
                    raise Exception("API request timed out after all retries")
            
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise e
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                await asyncio.sleep(2 ** attempt)
        
        raise Exception("All API attempts failed")
    
    def _parse_evaluation_response(self, response_text: str, prompt: str, response: str, metadata: Dict[str, Any]) -> EvaluationResult:
        """Parse Gemini's evaluation response into structured result"""
        try:
            # Clean up the response - sometimes Gemini adds extra text
            response_text = response_text.strip()
            
            # Look for JSON content
            if "```json" in response_text:
                start = response_text.find("```json") + 7
                end = response_text.find("```", start)
                json_text = response_text[start:end].strip()
            elif "{" in response_text and "}" in response_text:
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                json_text = response_text[start:end]
            else:
                raise ValueError("No JSON found in response")
            
            # Parse JSON
            eval_data = json.loads(json_text)
            
            # Validate required fields
            required_fields = ['instruction_following', 'completeness', 'accuracy', 'helpfulness', 'clarity', 'language_quality', 'hallucination_check']
            for field in required_fields:
                if field not in eval_data:
                    raise ValueError(f"Missing required field: {field}")
            
            # Convert scores to 0-10 scale and calculate average
            scores = []
            for field in required_fields:
                score = float(eval_data[field])
                # Ensure score is within 0-10 range
                score = max(0.0, min(10.0, score))
                scores.append(score)
            
            overall_score = sum(scores) / len(scores)
            
            # Create evaluation result
            return EvaluationResult(
                prompt=prompt,
                response=response,
                overall_score=overall_score,
                instruction_following=scores[0],
                completeness=scores[1],
                accuracy=scores[2],
                helpfulness=scores[3],
                clarity=scores[4],
                language_quality=scores[5],
                hallucination_check=scores[6],
                reasoning=eval_data.get('reasoning', 'No reasoning provided'),
                strengths=eval_data.get('strengths', []),
                weaknesses=eval_data.get('weaknesses', []),
                language_issues=eval_data.get('language_issues', []),
                hallucination_issues=eval_data.get('hallucination_issues', []),
                factual_errors=eval_data.get('factual_errors', []),
                irrelevant_content=eval_data.get('irrelevant_content', []),
                metadata=metadata or {}
            )
        
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.error(f"Failed to parse evaluation response: {e}")
            logger.debug(f"Raw response: {response_text}")
            
            # Fallback: create basic evaluation result
            return EvaluationResult(
                prompt=prompt,
                response=response,
                overall_score=5.0,  # Middle score on 0-10 scale
                instruction_following=5.0,
                completeness=5.0,
                accuracy=5.0,
                helpfulness=5.0,
                clarity=5.0,
                language_quality=5.0,
                hallucination_check=5.0,
                reasoning=f"Failed to parse evaluation response: {str(e)}",
                strengths=["Unable to analyze"],
                weaknesses=["Evaluation parsing failed"],
                language_issues=["Could not assess language quality"],
                hallucination_issues=["Could not assess hallucinations"],
                factual_errors=["Could not verify facts"],
                irrelevant_content=["Could not assess relevance"],
                metadata={"error": str(e), "raw_response": response_text[:500]}
            )
    
    async def evaluate(self, prompt: str, response: str, metadata: Dict[str, Any] = None) -> EvaluationResult:
        """Evaluate a single prompt-response pair with hallucination detection"""
        try:
            logger.info(f"Evaluating response with hallucination detection (length: {len(response)} chars)")
            
            # Create evaluation prompt
            eval_prompt = self._create_evaluation_prompt(prompt, response, metadata)
            
            # Call Gemini API
            gemini_response = await self._call_gemini_api(eval_prompt)
            
            # Parse response
            result = self._parse_evaluation_response(gemini_response, prompt, response, metadata)
            
            logger.info(f"Evaluation complete. Overall: {result.overall_score:.1f}/10, Hallucination: {result.hallucination_check:.1f}/10")
            return result
        
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return EvaluationResult(
                prompt=prompt,
                response=response,
                overall_score=0.0,
                instruction_following=0.0,
                completeness=0.0,
                accuracy=0.0,
                helpfulness=0.0,
                clarity=0.0,
                language_quality=0.0,
                hallucination_check=0.0,
                reasoning=f"Evaluation failed: {str(e)}",
                strengths=[],
                weaknesses=["Evaluation system error"],
                language_issues=["Could not assess language quality"],
                hallucination_issues=["Could not assess hallucinations"],
                factual_errors=["Could not verify facts"],
                irrelevant_content=["Could not assess relevance"],
                metadata={"error": str(e)}
            )

class GeminiEvaluator:
    """Main evaluator class with enhanced hallucination detection and .env support"""
    
    def __init__(self, api_key: str = None, model: str = "gemini-1.5-flash"):
        # Use provided API key or get from environment
        if api_key:
            self.api_key = api_key
        else:
            self.api_key = os.getenv("GEMINI_API_KEY")
        
        if not self.api_key:
            raise ValueError("Gemini API key not found. Please set GEMINI_API_KEY in your .env file or provide it directly.")
        
        self.judge = GeminiJudge(self.api_key, model)
        logger.info(f"Enhanced Gemini Evaluator initialized with hallucination detection using {model}")
        logger.info(f"API Key loaded: {'✅ Success' if self.api_key else '❌ Failed'}")
    
    async def evaluate_jsonl_file(self, input_file: str, output_file: str = None) -> List[EvaluationResult]:
        """Evaluate responses from JSONL file"""
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input file not found: {input_file}")
        
        # Default output file
        if not output_file:
            input_path = Path(input_file)
            output_file = input_path.parent / f"{input_path.stem}_evaluated.jsonl"
        
        results = []
        
        logger.info(f"Processing JSONL file: {input_file}")
        
        # Read input file
        with jsonlines.open(input_file, 'r') as reader:
            entries = list(reader)
        
        logger.info(f"Found {len(entries)} entries to evaluate")
        
        # Process each entry
        for i, entry in enumerate(entries, 1):
            try:
                # Extract required fields
                prompt = entry.get('prompt', '')
                response = entry.get('response', '')
                metadata = entry.get('metadata', {})
                
                if not prompt or not response:
                    logger.warning(f"Entry {i}: Missing prompt or response")
                    continue
                
                logger.info(f"Evaluating entry {i}/{len(entries)}")
                
                # Evaluate
                result = await self.judge.evaluate(prompt, response, metadata)
                results.append(result)
                
                # Save incrementally to avoid losing progress
                if i % 5 == 0:  # Save every 5 evaluations
                    self._save_results_jsonl(results, output_file)
                    logger.info(f"Saved {len(results)} results to {output_file}")
            
            except Exception as e:
                logger.error(f"Error evaluating entry {i}: {e}")
                continue
        
        # Final save
        self._save_results_jsonl(results, output_file)
        logger.info(f"Evaluation complete. {len(results)} results saved to {output_file}")
        
        return results
    
    def _save_results_jsonl(self, results: List[EvaluationResult], output_file: str):
        """Save results to JSONL file"""
        with jsonlines.open(output_file, 'w') as writer:
            for result in results:
                writer.write(result.to_dict())
    
    async def evaluate_interactive(self) -> List[EvaluationResult]:
        """Interactive evaluation mode for copy-paste input"""
        results = []
        
        print("\n🤖 Enhanced Gemini LLM Judge - Interactive Mode")
        print("="*70)
        print("Enhanced with Hallucination Detection & Language Quality Assessment")
        print("Each dimension scored 0-10, overall score is the average of all 7.")
        print("Now includes factual accuracy and relevance checking!")
        print(f"Using model: {self.judge.model}")
        print(f"API Key status: {'✅ Loaded from .env' if self.api_key else '❌ Not found'}")
        print("Enter prompt-response pairs for evaluation.")
        print("Type 'quit' to finish and see results.\n")
        
        while True:
            try:
                # Get prompt
                print("📝 Enter the PROMPT (or 'quit' to finish):")
                prompt = input().strip()
                
                if prompt.lower() == 'quit':
                    break
                
                if not prompt:
                    print("❌ Prompt cannot be empty. Try again.\n")
                    continue
                
                # Get response
                print("\n🤖 Enter the AI RESPONSE:")
                print("(You can paste multi-line text. Press Enter twice when done)")
                
                response_lines = []
                empty_lines = 0
                
                while True:
                    line = input()
                    if line.strip() == "":
                        empty_lines += 1
                        if empty_lines >= 2:  # Two consecutive empty lines = done
                            break
                    else:
                        empty_lines = 0
                        response_lines.append(line)
                
                response = "\n".join(response_lines).strip()
                
                if not response:
                    print("❌ Response cannot be empty. Try again.\n")
                    continue
                
                # Optional metadata
                print("\n📊 Enter any metadata (JSON format, or press Enter to skip):")
                metadata_input = input().strip()
                metadata = {}
                
                if metadata_input:
                    try:
                        metadata = json.loads(metadata_input)
                    except json.JSONDecodeError:
                        print("⚠️  Invalid JSON metadata, proceeding without it.")
                        metadata = {}
                
                # Evaluate
                print("\n🔍 Evaluating response (including hallucination detection)...")
                result = await self.judge.evaluate(prompt, response, metadata)
                results.append(result)
                
                # Show result summary
                print(f"\n✅ Evaluation Complete!")
                print(f"   📊 Overall Score: {result.overall_score:.1f}/10")
                print(f"   📋 Instruction Following: {result.instruction_following:.1f}/10")
                print(f"   📄 Completeness: {result.completeness:.1f}/10")
                print(f"   ✅ Accuracy: {result.accuracy:.1f}/10")
                print(f"   🤝 Helpfulness: {result.helpfulness:.1f}/10")
                print(f"   💡 Clarity: {result.clarity:.1f}/10")
                print(f"   🗣️  Language Quality: {result.language_quality:.1f}/10")
                print(f"   🚨 Hallucination Check: {result.hallucination_check:.1f}/10")
                
                # Show hallucination issues if any
                if result.hallucination_issues and result.hallucination_issues != ["Could not assess hallucinations"]:
                    print(f"\n🚨 Hallucination Issues Detected:")
                    for issue in result.hallucination_issues[:3]:  # Show top 3
                        print(f"   - {issue}")
                
                # Show factual errors if any
                if result.factual_errors and result.factual_errors != ["Could not verify facts"]:
                    print(f"\n❌ Factual Errors Detected:")
                    for error in result.factual_errors[:3]:  # Show top 3
                        print(f"   - {error}")
                
                # Show irrelevant content if any
                if result.irrelevant_content and result.irrelevant_content != ["Could not assess relevance"]:
                    print(f"\n📍 Irrelevant Content Detected:")
                    for content in result.irrelevant_content[:2]:  # Show top 2
                        print(f"   - {content}")
                
                print("\n" + "="*70 + "\n")
            
            except KeyboardInterrupt:
                print("\n\n⏹️  Interrupted by user. Showing results so far...")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("Please try again.\n")
        
        return results
    
    def display_results_summary(self, results: List[EvaluationResult]):
        """Display comprehensive results summary with hallucination analysis"""
        if not results:
            print("No results to display.")
            return
        
        print(f"\n📊 COMPREHENSIVE EVALUATION SUMMARY ({len(results)} responses)")
        print("="*80)
        
        # Calculate averages for all 7 dimensions
        avg_overall = sum(r.overall_score for r in results) / len(results)
        avg_instruction = sum(r.instruction_following for r in results) / len(results)
        avg_completeness = sum(r.completeness for r in results) / len(results)
        avg_accuracy = sum(r.accuracy for r in results) / len(results)
        avg_helpfulness = sum(r.helpfulness for r in results) / len(results)
        avg_clarity = sum(r.clarity for r in results) / len(results)
        avg_language = sum(r.language_quality for r in results) / len(results)
        avg_hallucination = sum(r.hallucination_check for r in results) / len(results)
        
        print(f"📈 AVERAGE SCORES (0-10 scale):")
        print(f"   📊 Overall Score:         {avg_overall:.1f}/10")
        print(f"   📋 Instruction Following: {avg_instruction:.1f}/10")
        print(f"   📄 Completeness:          {avg_completeness:.1f}/10")
        print(f"   ✅ Accuracy:              {avg_accuracy:.1f}/10")
        print(f"   🤝 Helpfulness:           {avg_helpfulness:.1f}/10")
        print(f"   💡 Clarity:               {avg_clarity:.1f}/10")
        print(f"   🗣️  Language Quality:      {avg_language:.1f}/10")
        print(f"   🚨 Hallucination Check:   {avg_hallucination:.1f}/10")
        
        # Hallucination analysis
        high_hallucination = [r for r in results if r.hallucination_check < 5.0]
        low_hallucination = [r for r in results if r.hallucination_check >= 8.0]
        
        print(f"\n🚨 HALLUCINATION ANALYSIS:")
        print(f"   Low Hallucination (8+/10): {len(low_hallucination)} responses ({len(low_hallucination)/len(results)*100:.1f}%)")
        print(f"   High Hallucination (<5/10): {len(high_hallucination)} responses ({len(high_hallucination)/len(results)*100:.1f}%)")
        
        # Language quality analysis
        poor_language = [r for r in results if r.language_quality < 5.0]
        excellent_language = [r for r in results if r.language_quality >= 8.0]
        
        print(f"\n🗣️  LANGUAGE QUALITY ANALYSIS:")
        print(f"   Excellent (8+/10): {len(excellent_language)} responses ({len(excellent_language)/len(results)*100:.1f}%)")
        print(f"   Poor (<5/10): {len(poor_language)} responses ({len(poor_language)/len(results)*100:.1f}%)")
        
        # Sort by overall score
        sorted_results = sorted(results, key=lambda x: x.overall_score, reverse=True)
        
        print(f"\n🏆 TOP 3 RESPONSES:")
        for i, result in enumerate(sorted_results[:3], 1):
            print(f"\n   #{i} - Overall: {result.overall_score:.1f}/10")
            print(f"       Prompt: {result.prompt[:50]}...")
            print(f"       Hallucination Score: {result.hallucination_check:.1f}/10")
            print(f"       Language Score: {result.language_quality:.1f}/10")
            print(f"       Strengths: {', '.join(result.strengths[:2])}")
        
        print(f"\n⚠️  BOTTOM 3 RESPONSES:")
        for i, result in enumerate(sorted_results[-3:], 1):
            print(f"\n   #{i} - Overall: {result.overall_score:.1f}/10")
            print(f"       Prompt: {result.prompt[:50]}...")
            print(f"       Hallucination Score: {result.hallucination_check:.1f}/10")
            print(f"       Issues: {', '.join(result.weaknesses[:2])}")
            if result.factual_errors and result.factual_errors != ["Could not verify facts"]:
                print(f"       Factual Error: {result.factual_errors[0][:60]}...")
        
        # Common hallucination issues
        all_hallucination_issues = []
        all_factual_errors = []
        for result in results:
            if result.hallucination_issues and result.hallucination_issues != ["Could not assess hallucinations"]:
                all_hallucination_issues.extend(result.hallucination_issues)
            if result.factual_errors and result.factual_errors != ["Could not verify facts"]:
                all_factual_errors.extend(result.factual_errors)
        
        if all_hallucination_issues:
            print(f"\n🚨 MOST COMMON HALLUCINATION ISSUES:")
            from collections import Counter
            issue_counts = Counter(all_hallucination_issues)
            for issue, count in issue_counts.most_common(5):
                print(f"   - {issue[:80]}... ({count} occurrences)")
        
        if all_factual_errors:
            print(f"\n❌ MOST COMMON FACTUAL ERRORS:")
            from collections import Counter
            error_counts = Counter(all_factual_errors)
            for error, count in error_counts.most_common(5):
                print(f"   - {error[:80]}... ({count} occurrences)")
        
        print("\n" + "="*80)

def get_api_key() -> str:
    """Get Gemini API key from .env file or user input"""
    # First try to load from .env
    api_key = os.getenv('GEMINI_API_KEY')
    
    if api_key:
        logger.info("✅ API key successfully loaded from .env file")
        return api_key
    
    # Fallback to user input if not in .env
    print("🔑 Gemini API Key Not Found in .env file")
    print("Make sure your .env file contains: GEMINI_API_KEY=your_key_here")
    print("Or get your free API key from: https://aistudio.google.com/app/apikey")
    api_key = input("Enter your Gemini API key: ").strip()
    
    if not api_key:
        raise ValueError("API key is required")
    
    return api_key

async def main():
    """Main function with CLI support and .env integration"""
    parser = argparse.ArgumentParser(description="Enhanced Gemini LLM Judge with Hallucination Detection")
    parser.add_argument('--input', '-i', type=str, help='Input JSONL file path')
    parser.add_argument('--output', '-o', type=str, help='Output JSONL file path')
    parser.add_argument('--model', '-m', type=str, default='gemini-1.5-flash', help='Gemini model to use')
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode')
    
    args = parser.parse_args()
    
    try:
        # Get API key from .env or user input
        api_key = get_api_key()
        
        # Initialize evaluator
        evaluator = GeminiEvaluator(api_key, args.model)
        
        results = []
        
        if args.input:
            # JSONL file mode
            print(f"📁 Processing JSONL file: {args.input}")
            results = await evaluator.evaluate_jsonl_file(args.input, args.output)
        
        elif args.interactive:
            # Interactive mode
            results = await evaluator.evaluate_interactive()
            
            # Save interactive results
            if results:
                output_file = f"gemini_evaluation_results_{int(time.time())}.jsonl"
                evaluator._save_results_jsonl(results, output_file)
                print(f"💾 Results saved to: {output_file}")
        
        else:
            # Default to interactive mode
            print("No input file specified. Starting enhanced interactive mode...")
            results = await evaluator.evaluate_interactive()
            
            # Save interactive results
            if results:
                output_file = f"gemini_evaluation_results_{int(time.time())}.jsonl"
                evaluator._save_results_jsonl(results, output_file)
                print(f"💾 Results saved to: {output_file}")
        
        # Display summary
        if results:
            evaluator.display_results_summary(results)
        else:
            print("No evaluations completed.")
    
    except KeyboardInterrupt:
        print("\n⏹️  Interrupted by user. Goodbye!")
    except Exception as e:
        logger.error(f"Application error: {e}")
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Check dependencies
    try:
        import jsonlines
        import aiohttp
        from dotenv import load_dotenv
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Install with: pip install jsonlines aiohttp python-dotenv")
        sys.exit(1)
    
    # Show .env status
    print(f"🔧 Environment Status:")
    print(f"   .env file: {'✅ Found' if os.path.exists('.env') else '❌ Not found'}")
    api_key_status = "✅ Loaded" if os.getenv('GEMINI_API_KEY') else "❌ Not found"
    print(f"   GEMINI_API_KEY: {api_key_status}")
    print(f"   Model: gemini-1.5-flash")
    print()
    
    # Run async main
    asyncio.run(main())