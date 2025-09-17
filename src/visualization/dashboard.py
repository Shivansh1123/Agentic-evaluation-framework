"""
Interactive dashboard and visualization module for the Agentic Evaluation Framework
Provides heatmaps, trend charts, and interactive visualizations
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import json

class EvaluationDashboard:
    """Interactive dashboard for evaluation results visualization"""
    
    def __init__(self):
        self.colors = {
            'excellent': '#2ecc71',  # Green
            'good': '#f39c12',       # Orange
            'fair': '#e67e22',       # Dark orange
            'poor': '#e74c3c',       # Red
            'primary': '#3498db',    # Blue
            'secondary': '#95a5a6',  # Gray
            'accent': '#9b59b6'      # Purple
        }
    
    def create_score_heatmap(self, evaluation_data: List[Dict[str, Any]], 
                           dimensions: List[str] = None) -> go.Figure:
        """Create a heatmap showing scores across agents and dimensions"""
        
        if dimensions is None:
            dimensions = ['instruction_following', 'hallucination_detection', 
                         'assumption_control', 'coherence_accuracy']
        
        # Prepare data
        agents = []
        scores_matrix = []
        
        for result in evaluation_data:
            agent_id = result.get('agent_response', {}).get('agent_id', 'unknown')
            agents.append(agent_id)
            
            scores = result.get('scores', {})
            row_scores = []
            for dim in dimensions:
                score = scores.get(dim, 0.0)
                row_scores.append(score)
            scores_matrix.append(row_scores)
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=scores_matrix,
            x=dimensions,
            y=agents,
            colorscale='RdYlGn',
            zmin=0,
            zmax=1,
            text=[[f"{score:.3f}" for score in row] for row in scores_matrix],
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title="Agent Performance Heatmap",
            xaxis_title="Evaluation Dimensions",
            yaxis_title="Agents",
            width=800,
            height=max(400, len(agents) * 30)
        )
        
        return fig
    
    def create_trend_chart(self, evaluation_history: List[Dict[str, Any]], 
                          dimension: str = 'composite_score') -> go.Figure:
        """Create a trend chart showing performance over time"""
        
        # Prepare data
        timestamps = []
        scores = []
        agents = []
        
        for result in evaluation_history:
            timestamp = result.get('evaluation_timestamp', datetime.now())
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            
            timestamps.append(timestamp)
            scores.append(result.get('scores', {}).get(dimension, 0.0))
            agents.append(result.get('agent_response', {}).get('agent_id', 'unknown'))
        
        # Create trend chart
        fig = go.Figure()
        
        # Group by agent
        agent_data = {}
        for i, agent in enumerate(agents):
            if agent not in agent_data:
                agent_data[agent] = {'timestamps': [], 'scores': []}
            agent_data[agent]['timestamps'].append(timestamps[i])
            agent_data[agent]['scores'].append(scores[i])
        
        # Add traces for each agent
        for agent, data in agent_data.items():
            fig.add_trace(go.Scatter(
                x=data['timestamps'],
                y=data['scores'],
                mode='lines+markers',
                name=agent,
                line=dict(width=2),
                marker=dict(size=6)
            ))
        
        fig.update_layout(
            title=f"{dimension.replace('_', ' ').title()} Trend Over Time",
            xaxis_title="Time",
            yaxis_title="Score",
            width=1000,
            height=500,
            hovermode='x unified'
        )
        
        return fig
    
    def create_dimension_radar_chart(self, evaluation_data: List[Dict[str, Any]], 
                                   agent_id: str = None) -> go.Figure:
        """Create a radar chart showing performance across dimensions"""
        
        dimensions = ['instruction_following', 'hallucination_detection', 
                     'assumption_control', 'coherence_accuracy']
        
        if agent_id:
            # Single agent radar chart
            agent_data = None
            for result in evaluation_data:
                if result.get('agent_response', {}).get('agent_id') == agent_id:
                    agent_data = result
                    break
            
            if not agent_data:
                raise ValueError(f"Agent {agent_id} not found in data")
            
            scores = agent_data.get('scores', {})
            values = [scores.get(dim, 0.0) for dim in dimensions]
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=dimensions,
                fill='toself',
                name=agent_id,
                line_color=self.colors['primary']
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=True,
                title=f"Performance Radar Chart - {agent_id}"
            )
        
        else:
            # Multiple agents radar chart
            fig = go.Figure()
            
            for result in evaluation_data:
                agent_id = result.get('agent_response', {}).get('agent_id', 'unknown')
                scores = result.get('scores', {})
                values = [scores.get(dim, 0.0) for dim in dimensions]
                
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=dimensions,
                    fill='toself',
                    name=agent_id,
                    opacity=0.6
                ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=True,
                title="Performance Radar Chart - All Agents"
            )
        
        return fig
    
    def create_score_distribution(self, evaluation_data: List[Dict[str, Any]], 
                                dimension: str = 'composite_score') -> go.Figure:
        """Create a histogram showing score distribution"""
        
        scores = []
        for result in evaluation_data:
            score = result.get('scores', {}).get(dimension, 0.0)
            scores.append(score)
        
        fig = go.Figure(data=go.Histogram(
            x=scores,
            nbinsx=20,
            marker_color=self.colors['primary'],
            opacity=0.7
        ))
        
        fig.update_layout(
            title=f"{dimension.replace('_', ' ').title()} Score Distribution",
            xaxis_title="Score",
            yaxis_title="Frequency",
            width=800,
            height=500
        )
        
        return fig
    
    def create_agent_comparison(self, evaluation_data: List[Dict[str, Any]], 
                              top_n: int = 10) -> go.Figure:
        """Create a bar chart comparing top agents"""
        
        # Sort agents by composite score
        sorted_data = sorted(evaluation_data, 
                           key=lambda x: x.get('scores', {}).get('composite_score', 0.0), 
                           reverse=True)
        
        top_agents = sorted_data[:top_n]
        
        agents = []
        composite_scores = []
        dimension_scores = {
            'instruction_following': [],
            'hallucination_detection': [],
            'assumption_control': [],
            'coherence_accuracy': []
        }
        
        for result in top_agents:
            agent_id = result.get('agent_response', {}).get('agent_id', 'unknown')
            agents.append(agent_id)
            
            scores = result.get('scores', {})
            composite_scores.append(scores.get('composite_score', 0.0))
            
            for dim in dimension_scores:
                dimension_scores[dim].append(scores.get(dim, 0.0))
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Composite Score', 'Instruction Following', 
                          'Hallucination Detection', 'Assumption Control'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Composite score
        fig.add_trace(
            go.Bar(x=agents, y=composite_scores, name='Composite Score', 
                  marker_color=self.colors['primary']),
            row=1, col=1
        )
        
        # Individual dimensions
        dimension_colors = [self.colors['excellent'], self.colors['good'], 
                          self.colors['fair'], self.colors['poor']]
        
        for i, (dim, scores) in enumerate(dimension_scores.items()):
            row = 2 if i >= 2 else 1
            col = 2 if i % 2 == 1 else 1
            
            fig.add_trace(
                go.Bar(x=agents, y=scores, name=dim.replace('_', ' ').title(),
                      marker_color=dimension_colors[i]),
                row=row, col=col
            )
        
        fig.update_layout(
            title=f"Top {top_n} Agents Comparison",
            height=800,
            showlegend=False
        )
        
        return fig
    
    def create_correlation_matrix(self, evaluation_data: List[Dict[str, Any]]) -> go.Figure:
        """Create a correlation matrix between dimensions"""
        
        dimensions = ['instruction_following', 'hallucination_detection', 
                     'assumption_control', 'coherence_accuracy', 'composite_score']
        
        # Prepare data
        data = []
        for result in evaluation_data:
            scores = result.get('scores', {})
            row = [scores.get(dim, 0.0) for dim in dimensions]
            data.append(row)
        
        # Calculate correlation matrix
        df = pd.DataFrame(data, columns=dimensions)
        correlation_matrix = df.corr()
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.index,
            colorscale='RdBu',
            zmin=-1,
            zmax=1,
            text=correlation_matrix.round(3).values,
            texttemplate="%{text}",
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title="Dimension Correlation Matrix",
            width=600,
            height=600
        )
        
        return fig
    
    def create_performance_quadrant(self, evaluation_data: List[Dict[str, Any]], 
                                  x_dim: str = 'instruction_following',
                                  y_dim: str = 'hallucination_detection') -> go.Figure:
        """Create a quadrant chart showing performance in two dimensions"""
        
        x_scores = []
        y_scores = []
        agents = []
        composite_scores = []
        
        for result in evaluation_data:
            agent_id = result.get('agent_response', {}).get('agent_id', 'unknown')
            agents.append(agent_id)
            
            scores = result.get('scores', {})
            x_scores.append(scores.get(x_dim, 0.0))
            y_scores.append(scores.get(y_dim, 0.0))
            composite_scores.append(scores.get('composite_score', 0.0))
        
        # Create scatter plot
        fig = go.Figure(data=go.Scatter(
            x=x_scores,
            y=y_scores,
            mode='markers+text',
            text=agents,
            textposition="top center",
            marker=dict(
                size=composite_scores,
                sizemode='diameter',
                sizeref=0.1,
                color=composite_scores,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Composite Score")
            ),
            hovertemplate=f"<b>%{{text}}</b><br>" +
                         f"{x_dim.replace('_', ' ').title()}: %{{x:.3f}}<br>" +
                         f"{y_dim.replace('_', ' ').title()}: %{{y:.3f}}<br>" +
                         "Composite Score: %{marker.color:.3f}<br>" +
                         "<extra></extra>"
        ))
        
        # Add quadrant lines
        fig.add_hline(y=0.5, line_dash="dash", line_color="gray", opacity=0.5)
        fig.add_vline(x=0.5, line_dash="dash", line_color="gray", opacity=0.5)
        
        fig.update_layout(
            title=f"Performance Quadrant: {x_dim.replace('_', ' ').title()} vs {y_dim.replace('_', ' ').title()}",
            xaxis_title=x_dim.replace('_', ' ').title(),
            yaxis_title=y_dim.replace('_', ' ').title(),
            width=800,
            height=600
        )
        
        return fig
    
    def create_dashboard_html(self, evaluation_data: List[Dict[str, Any]], 
                            output_file: str = "evaluation_dashboard.html") -> str:
        """Create a complete HTML dashboard"""
        
        # Create all visualizations
        heatmap = self.create_score_heatmap(evaluation_data)
        trend = self.create_trend_chart(evaluation_data)
        radar = self.create_dimension_radar_chart(evaluation_data)
        distribution = self.create_score_distribution(evaluation_data)
        comparison = self.create_agent_comparison(evaluation_data)
        correlation = self.create_correlation_matrix(evaluation_data)
        
        # Create HTML
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Agentic Evaluation Framework Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .dashboard {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
        .full-width {{ grid-column: 1 / -1; }}
        .chart {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ text-align: center; color: #2c3e50; }}
        h2 {{ color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
    </style>
</head>
<body>
    <h1>Agentic Evaluation Framework Dashboard</h1>
    <p style="text-align: center; color: #7f8c8d;">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    
    <div class="dashboard">
        <div class="chart full-width">
            <h2>Performance Heatmap</h2>
            <div id="heatmap"></div>
        </div>
        
        <div class="chart">
            <h2>Score Distribution</h2>
            <div id="distribution"></div>
        </div>
        
        <div class="chart">
            <h2>Performance Trend</h2>
            <div id="trend"></div>
        </div>
        
        <div class="chart full-width">
            <h2>Top Agents Comparison</h2>
            <div id="comparison"></div>
        </div>
        
        <div class="chart">
            <h2>Performance Radar</h2>
            <div id="radar"></div>
        </div>
        
        <div class="chart">
            <h2>Dimension Correlation</h2>
            <div id="correlation"></div>
        </div>
    </div>
    
    <script>
        // Render heatmap
        Plotly.newPlot('heatmap', {json.dumps(heatmap.to_json())});
        
        // Render distribution
        Plotly.newPlot('distribution', {json.dumps(distribution.to_json())});
        
        // Render trend
        Plotly.newPlot('trend', {json.dumps(trend.to_json())});
        
        // Render comparison
        Plotly.newPlot('comparison', {json.dumps(comparison.to_json())});
        
        // Render radar
        Plotly.newPlot('radar', {json.dumps(radar.to_json())});
        
        // Render correlation
        Plotly.newPlot('correlation', {json.dumps(correlation.to_json())});
    </script>
</body>
</html>
"""
        
        # Save to file
        with open(output_file, 'w') as f:
            f.write(html_content)
        
        return output_file
    
    def create_explanation_visualization(self, explanation_data: Dict[str, Any]) -> go.Figure:
        """Create a visualization for explanation data"""
        
        # Extract data
        agent_id = explanation_data.get('agent_id', 'unknown')
        composite_score = explanation_data.get('composite_score', 0.0)
        dimension_scores = explanation_data.get('dimension_scores', {})
        
        # Create gauge chart for composite score
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = composite_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"Composite Score - {agent_id}"},
            delta = {'reference': 0.5},
            gauge = {
                'axis': {'range': [None, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 0.2], 'color': "lightgray"},
                    {'range': [0.2, 0.4], 'color': "yellow"},
                    {'range': [0.4, 0.6], 'color': "orange"},
                    {'range': [0.6, 0.8], 'color': "lightgreen"},
                    {'range': [0.8, 1], 'color': "green"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.5
                }
            }
        ))
        
        fig.update_layout(height=400)
        
        return fig