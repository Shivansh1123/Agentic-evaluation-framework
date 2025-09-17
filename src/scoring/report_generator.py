"""
Report Generator for Agentic Evaluation Framework
Generates comprehensive reports, leaderboards, and visualizations
"""
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import asdict

from ..core.models import BatchEvaluationReport, EvaluationResult
from ..core.config import EvaluationConfig

logger = logging.getLogger(__name__)

class ReportGenerator:
    """Generates comprehensive evaluation reports and visualizations"""
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or EvaluationConfig()
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def generate_comprehensive_report(self, report: BatchEvaluationReport, 
                                    output_dir: str = "data/results") -> Dict[str, str]:
        """Generate comprehensive report with all outputs"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_prefix = f"evaluation_report_{timestamp}"
        
        generated_files = {}
        
        # 1. JSON report
        json_file = output_path / f"{report_prefix}.json"
        self._save_json_report(report, json_file)
        generated_files["json"] = str(json_file)
        
        # 2. CSV data
        csv_file = output_path / f"{report_prefix}_data.csv"
        self._save_csv_data(report, csv_file)
        generated_files["csv"] = str(csv_file)
        
        # 3. Summary report
        summary_file = output_path / f"{report_prefix}_summary.txt"
        self._save_summary_report(report, summary_file)
        generated_files["summary"] = str(summary_file)
        
        # 4. Detailed report
        detailed_file = output_path / f"{report_prefix}_detailed.txt"
        self._save_detailed_report(report, detailed_file)
        generated_files["detailed"] = str(detailed_file)
        
        # 5. Visualizations
        viz_dir = output_path / f"{report_prefix}_visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        viz_files = self._generate_visualizations(report, viz_dir)
        generated_files["visualizations"] = viz_files
        
        # 6. HTML report
        html_file = output_path / f"{report_prefix}.html"
        self._generate_html_report(report, html_file, generated_files)
        generated_files["html"] = str(html_file)
        
        logger.info(f"Generated comprehensive report: {len(generated_files)} files")
        return generated_files
    
    def generate_leaderboard(self, report: BatchEvaluationReport, 
                           top_n: int = 50) -> Dict[str, Any]:
        """Generate detailed leaderboard"""
        leaderboard_data = {
            "metadata": {
                "total_agents": len(report.results),
                "top_n": min(top_n, len(report.results)),
                "generated_at": datetime.now().isoformat(),
                "evaluation_period": {
                    "start": min(r.evaluation_timestamp for r in report.results).isoformat(),
                    "end": max(r.evaluation_timestamp for r in report.results).isoformat()
                }
            },
            "leaderboard": report.leaderboard[:top_n],
            "statistics": {
                "score_distribution": self._calculate_score_distribution(report.results),
                "dimension_analysis": self._analyze_dimensions(report.results),
                "performance_tiers": self._categorize_performance_tiers(report.results)
            }
        }
        
        return leaderboard_data
    
    def generate_agent_profile(self, result: EvaluationResult) -> Dict[str, Any]:
        """Generate detailed profile for a single agent"""
        profile = {
            "agent_id": result.agent_response.agent_id,
            "evaluation_timestamp": result.evaluation_timestamp.isoformat(),
            "scores": asdict(result.scores),
            "performance_analysis": self._analyze_agent_performance(result),
            "strengths": self._identify_strengths(result),
            "weaknesses": self._identify_weaknesses(result),
            "recommendations": self._generate_agent_recommendations(result),
            "detailed_feedback": result.detailed_feedback
        }
        
        return profile
    
    def _save_json_report(self, report: BatchEvaluationReport, file_path: Path) -> None:
        """Save full report as JSON"""
        with open(file_path, 'w') as f:
            json.dump(report.to_dict(), f, indent=2, default=str)
    
    def _save_csv_data(self, report: BatchEvaluationReport, file_path: Path) -> None:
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
                'evaluation_timestamp': result.evaluation_timestamp.isoformat(),
                'prompt': result.agent_response.prompt,
                'response': result.agent_response.response
            })
        
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False)
    
    def _save_summary_report(self, report: BatchEvaluationReport, file_path: Path) -> None:
        """Save summary report as text"""
        with open(file_path, 'w') as f:
            f.write("AGENTIC EVALUATION FRAMEWORK - SUMMARY REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Agents Evaluated: {report.total_responses}\n")
            f.write(f"Processing Time: {report.processing_time:.2f} seconds\n")
            f.write(f"Average Processing Time per Agent: {report.processing_time / report.total_responses:.3f} seconds\n\n")
            
            # Overall statistics
            f.write("OVERALL PERFORMANCE\n")
            f.write("-" * 20 + "\n")
            stats = report.summary_statistics
            f.write(f"Average Composite Score: {stats['composite_score']['mean']:.3f}\n")
            f.write(f"Score Range: {stats['composite_score']['min']:.3f} - {stats['composite_score']['max']:.3f}\n")
            f.write(f"Standard Deviation: {stats['composite_score']['std']:.3f}\n\n")
            
            # Dimension breakdown
            f.write("DIMENSION BREAKDOWN\n")
            f.write("-" * 20 + "\n")
            for dimension in ['instruction_following', 'hallucination_detection', 'assumption_control', 'coherence_accuracy']:
                if dimension in stats:
                    f.write(f"{dimension.replace('_', ' ').title()}: {stats[dimension]['mean']:.3f}\n")
            f.write("\n")
            
            # Top performers
            f.write("TOP 10 PERFORMERS\n")
            f.write("-" * 20 + "\n")
            for i, entry in enumerate(report.leaderboard[:10], 1):
                f.write(f"{i:2d}. {entry['agent_id']:<15} {entry['composite_score']:.3f}\n")
            f.write("\n")
            
            # Performance tiers
            tiers = self._categorize_performance_tiers(report.results)
            f.write("PERFORMANCE DISTRIBUTION\n")
            f.write("-" * 20 + "\n")
            for tier, count in tiers.items():
                percentage = (count / len(report.results)) * 100
                f.write(f"{tier}: {count} agents ({percentage:.1f}%)\n")
    
    def _save_detailed_report(self, report: BatchEvaluationReport, file_path: Path) -> None:
        """Save detailed report with individual agent analysis"""
        with open(file_path, 'w') as f:
            f.write("AGENTIC EVALUATION FRAMEWORK - DETAILED REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Individual agent analysis
            for i, result in enumerate(report.results, 1):
                f.write(f"AGENT {i}: {result.agent_response.agent_id}\n")
                f.write("-" * 30 + "\n")
                f.write(f"Composite Score: {result.scores.composite_score:.3f}\n")
                f.write(f"Instruction Following: {result.scores.instruction_following:.3f}\n")
                f.write(f"Hallucination Detection: {result.scores.hallucination_detection:.3f}\n")
                f.write(f"Assumption Control: {result.scores.assumption_control:.3f}\n")
                f.write(f"Coherence & Accuracy: {result.scores.coherence_accuracy:.3f}\n")
                f.write(f"Processing Time: {result.processing_time:.3f}s\n\n")
                
                # Detailed feedback summary
                if 'instruction_following' in result.detailed_feedback:
                    if_feedback = result.detailed_feedback['instruction_following']
                    f.write(f"Instruction Following Analysis:\n")
                    f.write(f"  Requirements Found: {if_feedback.get('requirements_found', 0)}\n")
                    f.write(f"  DRFR Score: {if_feedback.get('drfr_score', 0):.3f}\n")
                    f.write(f"  Task Completion: {if_feedback.get('task_completion', 0):.3f}\n\n")
                
                if 'hallucination_detection' in result.detailed_feedback:
                    hd_feedback = result.detailed_feedback['hallucination_detection']
                    f.write(f"Hallucination Detection Analysis:\n")
                    f.write(f"  Risk Level: {hd_feedback.get('risk_level', 'UNKNOWN')}\n")
                    f.write(f"  Claims Analyzed: {hd_feedback.get('factual_analysis', {}).get('claims_analyzed', 0)}\n")
                    f.write(f"  External Verification: {hd_feedback.get('external_verification', {}).get('enabled', False)}\n\n")
                
                f.write("\n" + "="*50 + "\n\n")
    
    def _generate_visualizations(self, report: BatchEvaluationReport, 
                               output_dir: Path) -> List[str]:
        """Generate visualization plots"""
        generated_files = []
        
        # 1. Score distribution histogram
        fig, ax = plt.subplots(figsize=(10, 6))
        scores = [r.scores.composite_score for r in report.results]
        ax.hist(scores, bins=20, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Composite Score')
        ax.set_ylabel('Number of Agents')
        ax.set_title('Distribution of Composite Scores')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        hist_file = output_dir / "score_distribution.png"
        plt.savefig(hist_file, dpi=300, bbox_inches='tight')
        plt.close()
        generated_files.append(str(hist_file))
        
        # 2. Dimension comparison radar chart
        self._create_radar_chart(report, output_dir / "dimension_comparison.png")
        generated_files.append(str(output_dir / "dimension_comparison.png"))
        
        # 3. Performance scatter plot
        self._create_scatter_plot(report, output_dir / "performance_scatter.png")
        generated_files.append(str(output_dir / "performance_scatter.png"))
        
        # 4. Processing time analysis
        self._create_processing_time_plot(report, output_dir / "processing_time.png")
        generated_files.append(str(output_dir / "processing_time.png"))
        
        return generated_files
    
    def _create_radar_chart(self, report: BatchEvaluationReport, file_path: Path) -> None:
        """Create radar chart for dimension comparison"""
        # Calculate average scores for each dimension
        dimensions = ['instruction_following', 'hallucination_detection', 'assumption_control', 'coherence_accuracy']
        avg_scores = []
        
        for dim in dimensions:
            scores = [getattr(r.scores, dim) for r in report.results]
            avg_scores.append(sum(scores) / len(scores))
        
        # Create radar chart
        angles = [n / len(dimensions) * 2 * 3.14159 for n in range(len(dimensions))]
        angles += angles[:1]  # Complete the circle
        avg_scores += avg_scores[:1]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        ax.plot(angles, avg_scores, 'o-', linewidth=2, label='Average Performance')
        ax.fill(angles, avg_scores, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([d.replace('_', ' ').title() for d in dimensions])
        ax.set_ylim(0, 1)
        ax.set_title('Average Performance by Dimension', size=16, pad=20)
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_scatter_plot(self, report: BatchEvaluationReport, file_path: Path) -> None:
        """Create scatter plot of performance metrics"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        scores = [r.scores for r in report.results]
        composite = [s.composite_score for s in scores]
        
        # Instruction Following vs Composite
        ax1.scatter([s.instruction_following for s in scores], composite, alpha=0.6)
        ax1.set_xlabel('Instruction Following')
        ax1.set_ylabel('Composite Score')
        ax1.set_title('Instruction Following vs Composite Score')
        ax1.grid(True, alpha=0.3)
        
        # Hallucination Detection vs Composite
        ax2.scatter([s.hallucination_detection for s in scores], composite, alpha=0.6)
        ax2.set_xlabel('Hallucination Detection')
        ax2.set_ylabel('Composite Score')
        ax2.set_title('Hallucination Detection vs Composite Score')
        ax2.grid(True, alpha=0.3)
        
        # Assumption Control vs Composite
        ax3.scatter([s.assumption_control for s in scores], composite, alpha=0.6)
        ax3.set_xlabel('Assumption Control')
        ax3.set_ylabel('Composite Score')
        ax3.set_title('Assumption Control vs Composite Score')
        ax3.grid(True, alpha=0.3)
        
        # Coherence & Accuracy vs Composite
        ax4.scatter([s.coherence_accuracy for s in scores], composite, alpha=0.6)
        ax4.set_xlabel('Coherence & Accuracy')
        ax4.set_ylabel('Composite Score')
        ax4.set_title('Coherence & Accuracy vs Composite Score')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_processing_time_plot(self, report: BatchEvaluationReport, file_path: Path) -> None:
        """Create processing time analysis plot"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        processing_times = [r.processing_time for r in report.results]
        composite_scores = [r.scores.composite_score for r in report.results]
        
        # Processing time histogram
        ax1.hist(processing_times, bins=20, alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Processing Time (seconds)')
        ax1.set_ylabel('Number of Agents')
        ax1.set_title('Distribution of Processing Times')
        ax1.grid(True, alpha=0.3)
        
        # Processing time vs performance
        ax2.scatter(processing_times, composite_scores, alpha=0.6)
        ax2.set_xlabel('Processing Time (seconds)')
        ax2.set_ylabel('Composite Score')
        ax2.set_title('Processing Time vs Performance')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_html_report(self, report: BatchEvaluationReport, 
                            html_file: Path, generated_files: Dict[str, str]) -> None:
        """Generate HTML report"""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Agentic Evaluation Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .metric {{ display: inline-block; margin: 10px; padding: 10px; background-color: #e8f4f8; border-radius: 3px; }}
                .leaderboard {{ border-collapse: collapse; width: 100%; }}
                .leaderboard th, .leaderboard td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                .leaderboard th {{ background-color: #f2f2f2; }}
                .visualization {{ text-align: center; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Agentic Evaluation Framework Report</h1>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <div class="section">
                <h2>Summary Statistics</h2>
                <div class="metric">
                    <strong>Total Agents:</strong> {report.total_responses}
                </div>
                <div class="metric">
                    <strong>Processing Time:</strong> {report.processing_time:.2f}s
                </div>
                <div class="metric">
                    <strong>Average Score:</strong> {report.summary_statistics.get('composite_score', {}).get('mean', 0):.3f}
                </div>
            </div>
            
            <div class="section">
                <h2>Top 10 Performers</h2>
                <table class="leaderboard">
                    <tr>
                        <th>Rank</th>
                        <th>Agent ID</th>
                        <th>Composite Score</th>
                        <th>Instruction Following</th>
                        <th>Hallucination Detection</th>
                        <th>Assumption Control</th>
                        <th>Coherence & Accuracy</th>
                    </tr>
        """
        
        for entry in report.leaderboard[:10]:
            html_content += f"""
                    <tr>
                        <td>{entry['rank']}</td>
                        <td>{entry['agent_id']}</td>
                        <td>{entry['composite_score']:.3f}</td>
                        <td>{entry['instruction_following']:.3f}</td>
                        <td>{entry['hallucination_detection']:.3f}</td>
                        <td>{entry['assumption_control']:.3f}</td>
                        <td>{entry['coherence_accuracy']:.3f}</td>
                    </tr>
            """
        
        html_content += """
                </table>
            </div>
            
            <div class="section">
                <h2>Visualizations</h2>
        """
        
        if "visualizations" in generated_files:
            for viz_file in generated_files["visualizations"]:
                viz_name = Path(viz_file).name
                html_content += f"""
                <div class="visualization">
                    <h3>{viz_name.replace('_', ' ').replace('.png', '').title()}</h3>
                    <img src="{viz_name}" alt="{viz_name}" style="max-width: 100%; height: auto;">
                </div>
                """
        
        html_content += """
            </div>
            
            <div class="section">
                <h2>Download Reports</h2>
                <ul>
        """
        
        for file_type, file_path in generated_files.items():
            if file_type != "visualizations":
                file_name = Path(file_path).name
                html_content += f'<li><a href="{file_name}">{file_type.upper()} Report</a></li>'
        
        html_content += """
                </ul>
            </div>
        </body>
        </html>
        """
        
        with open(html_file, 'w') as f:
            f.write(html_content)
    
    def _calculate_score_distribution(self, results: List[EvaluationResult]) -> Dict[str, int]:
        """Calculate score distribution"""
        distribution = {"excellent": 0, "good": 0, "fair": 0, "poor": 0}
        
        for result in results:
            score = result.scores.composite_score
            if score >= 0.8:
                distribution["excellent"] += 1
            elif score >= 0.6:
                distribution["good"] += 1
            elif score >= 0.4:
                distribution["fair"] += 1
            else:
                distribution["poor"] += 1
        
        return distribution
    
    def _analyze_dimensions(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Analyze performance across dimensions"""
        dimensions = ['instruction_following', 'hallucination_detection', 'assumption_control', 'coherence_accuracy']
        analysis = {}
        
        for dim in dimensions:
            scores = [getattr(r.scores, dim) for r in results]
            analysis[dim] = {
                "mean": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores),
                "std": self._calculate_std_dev(scores)
            }
        
        return analysis
    
    def _categorize_performance_tiers(self, results: List[EvaluationResult]) -> Dict[str, int]:
        """Categorize agents into performance tiers"""
        tiers = {"excellent": 0, "good": 0, "fair": 0, "poor": 0}
        
        for result in results:
            score = result.scores.composite_score
            if score >= 0.8:
                tiers["excellent"] += 1
            elif score >= 0.6:
                tiers["good"] += 1
            elif score >= 0.4:
                tiers["fair"] += 1
            else:
                tiers["poor"] += 1
        
        return tiers
    
    def _analyze_agent_performance(self, result: EvaluationResult) -> Dict[str, Any]:
        """Analyze individual agent performance"""
        scores = result.scores
        return {
            "overall_grade": self._calculate_grade(scores.composite_score),
            "strongest_dimension": self._find_strongest_dimension(scores),
            "weakest_dimension": self._find_weakest_dimension(scores),
            "performance_consistency": self._calculate_consistency(scores)
        }
    
    def _identify_strengths(self, result: EvaluationResult) -> List[str]:
        """Identify agent strengths"""
        strengths = []
        scores = result.scores
        
        if scores.instruction_following >= 0.8:
            strengths.append("Excellent instruction following")
        if scores.hallucination_detection >= 0.8:
            strengths.append("Strong hallucination detection")
        if scores.assumption_control >= 0.8:
            strengths.append("Good assumption control")
        if scores.coherence_accuracy >= 0.8:
            strengths.append("High coherence and accuracy")
        
        return strengths if strengths else ["No outstanding strengths identified"]
    
    def _identify_weaknesses(self, result: EvaluationResult) -> List[str]:
        """Identify agent weaknesses"""
        weaknesses = []
        scores = result.scores
        
        if scores.instruction_following < 0.6:
            weaknesses.append("Poor instruction following")
        if scores.hallucination_detection < 0.6:
            weaknesses.append("Weak hallucination detection")
        if scores.assumption_control < 0.6:
            weaknesses.append("Poor assumption control")
        if scores.coherence_accuracy < 0.6:
            weaknesses.append("Low coherence and accuracy")
        
        return weaknesses if weaknesses else ["No major weaknesses identified"]
    
    def _generate_agent_recommendations(self, result: EvaluationResult) -> List[str]:
        """Generate recommendations for agent improvement"""
        recommendations = []
        scores = result.scores
        
        if scores.instruction_following < 0.7:
            recommendations.append("Improve instruction following by better understanding requirements")
        if scores.hallucination_detection < 0.7:
            recommendations.append("Enhance fact-checking and reduce hallucination risk")
        if scores.assumption_control < 0.7:
            recommendations.append("Add more qualifying language and reduce overconfident claims")
        if scores.coherence_accuracy < 0.7:
            recommendations.append("Improve response coherence and accuracy")
        
        return recommendations if recommendations else ["Continue current performance level"]
    
    def _calculate_grade(self, score: float) -> str:
        """Calculate letter grade from score"""
        if score >= 0.9:
            return "A+"
        elif score >= 0.8:
            return "A"
        elif score >= 0.7:
            return "B+"
        elif score >= 0.6:
            return "B"
        elif score >= 0.5:
            return "C+"
        elif score >= 0.4:
            return "C"
        else:
            return "D"
    
    def _find_strongest_dimension(self, scores) -> str:
        """Find the strongest performance dimension"""
        dimension_scores = {
            "instruction_following": scores.instruction_following,
            "hallucination_detection": scores.hallucination_detection,
            "assumption_control": scores.assumption_control,
            "coherence_accuracy": scores.coherence_accuracy
        }
        return max(dimension_scores, key=dimension_scores.get)
    
    def _find_weakest_dimension(self, scores) -> str:
        """Find the weakest performance dimension"""
        dimension_scores = {
            "instruction_following": scores.instruction_following,
            "hallucination_detection": scores.hallucination_detection,
            "assumption_control": scores.assumption_control,
            "coherence_accuracy": scores.coherence_accuracy
        }
        return min(dimension_scores, key=dimension_scores.get)
    
    def _calculate_consistency(self, scores) -> float:
        """Calculate performance consistency across dimensions"""
        dimension_scores = [
            scores.instruction_following,
            scores.hallucination_detection,
            scores.assumption_control,
            scores.coherence_accuracy
        ]
        return 1.0 - self._calculate_std_dev(dimension_scores)
    
    def _calculate_std_dev(self, scores: List[float]) -> float:
        """Calculate standard deviation"""
        if len(scores) < 2:
            return 0.0
        
        mean = sum(scores) / len(scores)
        variance = sum((x - mean) ** 2 for x in scores) / len(scores)
        return variance ** 0.5

# Example usage
if __name__ == "__main__":
    from ..core.models import AgentResponse, BatchEvaluationReport, EvaluationScores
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
        for i in range(1, 6)
    ]
    
    # Create sample scores
    results = []
    for i, response in enumerate(responses):
        scores = EvaluationScores(
            instruction_following=0.7 + (i * 0.05),
            hallucination_detection=0.8 - (i * 0.03),
            assumption_control=0.6 + (i * 0.04),
            coherence_accuracy=0.75 + (i * 0.02),
            composite_score=0.7 + (i * 0.03),
            confidence_intervals={}
        )
        
        from ..core.models import EvaluationResult
        result = EvaluationResult(
            agent_response=response,
            scores=scores,
            detailed_feedback={},
            processing_time=1.0 + (i * 0.1),
            evaluation_timestamp=datetime.now()
        )
        results.append(result)
    
    # Create batch report
    report = BatchEvaluationReport(
        total_responses=len(responses),
        processing_time=5.0,
        results=results,
        summary_statistics={},
        leaderboard=[],
        generated_at=datetime.now()
    )
    
    # Generate report
    generator = ReportGenerator()
    files = generator.generate_comprehensive_report(report, "data/results")
    
    print("Generated files:")
    for file_type, file_path in files.items():
        print(f"  {file_type}: {file_path}")
