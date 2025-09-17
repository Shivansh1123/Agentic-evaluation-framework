#!/usr/bin/env python3
"""
Simple Streamlit App for Agentic Evaluation Framework
A streamlined version that works with the current codebase
"""
import streamlit as st
import sys
import os
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime
from typing import List, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add src to path
sys.path.insert(0, 'src')

# Page configuration
st.set_page_config(
    page_title="Agentic Evaluation Framework",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .evaluation-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
        color: #333333 !important;
    }
    .evaluation-section h2 {
        color: #333333 !important;
    }
    .evaluation-section p {
        color: #333333 !important;
    }
    .evaluation-section ul {
        color: #333333 !important;
    }
    .evaluation-section li {
        color: #333333 !important;
    }
    .deliverable-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    .score-comparison {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .ml-score-card {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    .rule-score-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1rem;
        border-radius: 10px;
        color: #333;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    .hybrid-score-card {
        background: linear-gradient(135deg, #d299c2 0%, #fef9d7 100%);
        padding: 1rem;
        border-radius: 10px;
        color: #333;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-left: 20px;
        padding-right: 20px;
        color: #333333;
    }
    .stTabs [aria-selected="true"] {
        background-color: #667eea;
        color: white !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #e0e0e0;
        color: #333333;
    }
    .performance-metric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

def initialize_framework(use_gemini: bool = False, max_workers: int = 4):
    """Initialize the evaluation framework"""
    try:
        from framework import AgenticEvaluationFramework
        return AgenticEvaluationFramework(
            max_workers=max_workers,
            use_llm_judges=use_gemini
        )
    except Exception as e:
        st.error(f"Failed to initialize framework: {e}")
        return None

def create_sample_data(num_responses: int = 100) -> List[Dict[str, Any]]:
    """Create sample data for testing"""
    
    sample_prompts = [
        "List 3 benefits of renewable energy and explain each.",
        "Explain the concept of artificial intelligence.",
        "What are the main challenges in climate change?",
        "Describe the process of photosynthesis.",
        "What is the importance of biodiversity?",
        "Explain how machine learning works.",
        "What are the benefits of exercise?",
        "Describe the water cycle.",
        "What is the role of government in society?",
        "Explain the concept of democracy."
    ]
    
    sample_responses = [
        "Renewable energy has three key benefits: 1) Environmental protection - reduces greenhouse gas emissions. 2) Economic benefits - creates jobs in clean energy sector. 3) Energy independence - reduces reliance on fossil fuels.",
        "AI is a technology that enables machines to perform tasks that typically require human intelligence, such as learning, reasoning, and problem-solving.",
        "Climate change presents several challenges including rising global temperatures, extreme weather events, sea level rise, and ecosystem disruption.",
        "Photosynthesis is the process by which plants convert sunlight, carbon dioxide, and water into glucose and oxygen.",
        "Biodiversity is important because it maintains ecosystem stability, provides resources for humans, and supports genetic diversity.",
        "Machine learning is a subset of AI that enables computers to learn and improve from experience without being explicitly programmed.",
        "Exercise provides numerous benefits including improved cardiovascular health, stronger muscles, better mental health, and increased longevity.",
        "The water cycle is the continuous movement of water through evaporation, condensation, and precipitation processes.",
        "Government plays a crucial role in maintaining law and order, providing public services, and protecting citizens' rights.",
        "Democracy is a system of government where power is vested in the people, who exercise it through elected representatives."
    ]
    
    responses = []
    for i in range(num_responses):
        responses.append({
            "agent_id": f"agent_{i:04d}",
            "prompt": sample_prompts[i % len(sample_prompts)],
            "response": sample_responses[i % len(sample_responses)],
            "metadata": {
                "model": f"model_{i % 3}",
                "temperature": 0.7,
                "timestamp": datetime.now().isoformat()
            }
        })
    
    return responses

def mock_evaluation(prompt: str, response: str, agent_id: str) -> Dict[str, Any]:
    """Mock evaluation function for demo purposes"""
    
    # Simulate evaluation time
    time.sleep(0.1)
    
    # Mock scores (simulate realistic evaluation)
    import random
    random.seed(hash(agent_id) % 1000)  # Consistent results for same agent
    
    scores = {
        'instruction_following': random.uniform(0.6, 0.9),
        'hallucination_detection': random.uniform(0.7, 0.95),
        'assumption_control': random.uniform(0.5, 0.8),
        'coherence_accuracy': random.uniform(0.6, 0.85),
        'composite_score': 0.0
    }
    
    # Calculate composite score
    weights = {
        'instruction_following': 0.3,
        'hallucination_detection': 0.3,
        'assumption_control': 0.2,
        'coherence_accuracy': 0.2
    }
    
    scores['composite_score'] = sum(
        scores[dim] * weight for dim, weight in weights.items()
    )
    
    return {
        "agent_response": {
            "agent_id": agent_id,
            "prompt": prompt,
            "response": response,
            "metadata": {},
            "timestamp": datetime.now().isoformat()
        },
        "scores": scores,
        "processing_time": 0.1,
        "evaluation_timestamp": datetime.now().isoformat()
    }

def create_score_radar_chart(scores: Dict[str, float]) -> go.Figure:
    """Create a radar chart for evaluation scores"""
    categories = list(scores.keys())
    values = list(scores.values())
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Scores',
        line_color='rgb(102, 126, 234)',
        fillcolor='rgba(102, 126, 234, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title="Evaluation Scores Radar Chart",
        font=dict(size=12)
    )
    
    return fig

def create_score_comparison_chart(evaluation_result: Dict) -> go.Figure:
    """Create a comparison chart for rule-based, ML, and hybrid scores"""
    
    # Extract scores
    scores = evaluation_result.get('scores', {})
    llm_judge = evaluation_result.get('llm_judge', {})
    
    # Rule-based scores (core evaluation)
    rule_based_scores = {
        'Instruction Following': scores.get('instruction_following', 0),
        'Hallucination Detection': scores.get('hallucination_detection', 0),
        'Assumption Control': scores.get('assumption_control', 0),
        'Coherence & Accuracy': scores.get('coherence_accuracy', 0)
    }
    
    # ML scores (Gemini judge)
    ml_scores = {}
    if llm_judge and llm_judge.get('metadata'):
        gemini_analysis = llm_judge['metadata']
        ml_scores = {
            'Instruction Following': gemini_analysis.get('instruction_following', 0) / 10.0,
            'Completeness': gemini_analysis.get('completeness', 0) / 10.0,
            'Accuracy': gemini_analysis.get('accuracy', 0) / 10.0,
            'Helpfulness': gemini_analysis.get('helpfulness', 0) / 10.0,
            'Clarity': gemini_analysis.get('clarity', 0) / 10.0,
            'Language Quality': gemini_analysis.get('language_quality', 0) / 10.0,
            'Hallucination Check': gemini_analysis.get('hallucination_check', 0) / 10.0
        }
    else:
        # Fallback to LLM judge score if available
        ml_score = llm_judge.get('score', 0) if llm_judge else 0
        ml_scores = {
            'Overall ML Score': ml_score
        }
    
    # Hybrid scores (weighted combination)
    hybrid_scores = {}
    if ml_scores and 'Overall ML Score' not in ml_scores:
        # Calculate hybrid scores for matching dimensions
        for dim in rule_based_scores:
            if dim in ml_scores:
                hybrid_scores[dim] = (rule_based_scores[dim] * 0.6) + (ml_scores[dim] * 0.4)
            else:
                hybrid_scores[dim] = rule_based_scores[dim]
    else:
        # Use rule-based scores as hybrid if no detailed ML scores
        hybrid_scores = rule_based_scores.copy()
    
    # Create the chart
    fig = go.Figure()
    
    # Add rule-based scores
    fig.add_trace(go.Scatter(
        x=list(rule_based_scores.keys()),
        y=list(rule_based_scores.values()),
        mode='lines+markers',
        name='Rule-based',
        line=dict(color='#1f77b4', width=4),
        marker=dict(size=10, symbol='circle')
    ))
    
    # Add ML scores (only for matching dimensions or overall)
    if ml_scores:
        if 'Overall ML Score' in ml_scores:
            # Single ML score - show as horizontal line
            fig.add_hline(
                y=ml_scores['Overall ML Score'],
                line_dash="dash",
                line_color="#ff7f0e",
                line_width=4,
                annotation_text=f"ML Judge Score: {ml_scores['Overall ML Score']:.3f}",
                annotation_position="top right"
            )
        else:
            # Multiple ML scores - show as line
            ml_dims = [dim for dim in rule_based_scores.keys() if dim in ml_scores]
            ml_vals = [ml_scores[dim] for dim in ml_dims]
            fig.add_trace(go.Scatter(
                x=ml_dims,
                y=ml_vals,
                mode='lines+markers',
                name='ML Judge',
                line=dict(color='#ff7f0e', width=4, dash='dash'),
                marker=dict(size=10, symbol='diamond')
            ))
    
    # Add hybrid scores
    fig.add_trace(go.Scatter(
        x=list(hybrid_scores.keys()),
        y=list(hybrid_scores.values()),
        mode='lines+markers',
        name='Hybrid (60% Rule + 40% ML)',
        line=dict(color='#2ca02c', width=4, dash='dot'),
        marker=dict(size=10, symbol='square')
    ))
    
    # Add score lines for better visibility
    fig.add_hline(y=0.8, line_dash="dot", line_color="green", opacity=0.3, 
                  annotation_text="Excellent (0.8+)", annotation_position="right")
    fig.add_hline(y=0.6, line_dash="dot", line_color="orange", opacity=0.3,
                  annotation_text="Good (0.6+)", annotation_position="right")
    fig.add_hline(y=0.4, line_dash="dot", line_color="red", opacity=0.3,
                  annotation_text="Fair (0.4+)", annotation_position="right")
    
    fig.update_layout(
        title="📊 Score Comparison: Rule-based vs ML vs Hybrid",
        xaxis_title="Evaluation Dimensions",
        yaxis_title="Score (0-1)",
        yaxis=dict(range=[0, 1]),
        hovermode='x unified',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        ),
        font=dict(size=12),
        height=500
    )
    
    return fig

def create_performance_heatmap(evaluation_results: List[Dict]) -> go.Figure:
    """Create a heatmap of performance across agents and dimensions"""
    if not evaluation_results:
        return go.Figure()
    
    # Extract data
    agents = [r['agent_response']['agent_id'] for r in evaluation_results]
    dimensions = ['instruction_following', 'hallucination_detection', 'assumption_control', 'coherence_accuracy']
    
    # Create matrix
    matrix = []
    for agent in agents:
        agent_scores = []
        for dim in dimensions:
            score = next((r['scores'].get(dim, 0) for r in evaluation_results if r['agent_response']['agent_id'] == agent), 0)
            agent_scores.append(score)
        matrix.append(agent_scores)
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=dimensions,
        y=agents,
        colorscale='RdYlGn',
        zmin=0,
        zmax=1,
        text=[[f"{score:.3f}" for score in row] for row in matrix],
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Performance Heatmap Across Agents and Dimensions",
        xaxis_title="Evaluation Dimensions",
        yaxis_title="Agents",
        font=dict(size=12)
    )
    
    return fig

def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<h1 class="main-header">🤖 Agentic Evaluation Framework</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem; color: #666;">
        A comprehensive framework for evaluating AI agents across multiple dimensions
    </div>
    """, unsafe_allow_html=True)
    
    # Load environment variables from .env file
    from dotenv import load_dotenv
    load_dotenv()
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    use_mock = st.sidebar.checkbox("Use Mock Evaluation", value=False, help="Use mock evaluation for demo purposes")
    
    # Check for Gemini API key in environment
    gemini_api_key = os.getenv('GEMINI_API_KEY')
    if gemini_api_key:
        use_gemini = st.sidebar.checkbox("Use Gemini LLM Judge", value=True, help="Use Gemini for AI-based evaluation")
        st.sidebar.success("✅ Gemini API key loaded from .env file")
    else:
        use_gemini = False
        st.sidebar.warning("⚠️ GEMINI_API_KEY not found in .env file")
        st.sidebar.info("Add GEMINI_API_KEY=your_key to .env file to enable Gemini evaluation")
    
    max_workers = st.sidebar.slider("Max Workers", min_value=1, max_value=8, value=4)
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🏠 Home", 
        "📝 Single Evaluation", 
        "📊 Batch Processing", 
        "📈 Analytics", 
        "🔍 Explainability", 
        "🎯 Deliverables"
    ])
    
    with tab1:
        st.markdown("""
        <div class="evaluation-section">
            <h2>🎯 Welcome to the Agentic Evaluation Framework</h2>
            <p>This comprehensive framework evaluates AI agents across multiple dimensions to ensure they:</p>
            <ul>
                <li>✅ Follow instructions exactly</li>
                <li>✅ Don't hallucinate facts</li>
                <li>✅ Avoid unwarranted assumptions</li>
                <li>✅ Provide coherent and accurate responses</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h3>4 Core Dimensions</h3>
                <p>Instruction Following, Hallucination Detection, Assumption Control, Coherence & Accuracy</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h3>Parallel Processing</h3>
                <p>4-8x faster evaluation with multi-core processing</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h3>LLM Judges</h3>
                <p>AI-based evaluation with ensemble consensus</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="metric-card">
                <h3>Explainable AI</h3>
                <p>Detailed score breakdowns and recommendations</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Framework Overview
        st.subheader("🏗️ Framework Architecture")
        
        col5, col6 = st.columns(2)
        
        with col5:
            st.markdown("""
            **🔧 Rule-Based Evaluation**
            - Enhanced Instruction Following (DRFR scoring)
            - Advanced Hallucination Detection
            - Assumption Control Analysis
            - Coherence & Accuracy Assessment
            """)
            
            st.markdown("""
            **🤖 ML-Based Evaluation**
            - Gemini 1.5 Flash Integration
            - 7-Dimensional Analysis
            - Confidence Scoring
            - Detailed Reasoning
            """)
        
        with col6:
            st.markdown("""
            **🔄 Hybrid Approach**
            - 60% Rule-based + 40% ML
            - Best of both worlds
            - Comprehensive coverage
            - Balanced evaluation
            """)
            
            st.markdown("""
            **📊 Advanced Features**
            - Real-time Visualizations
            - Interactive Dashboards
            - Performance Analytics
            - Export Capabilities
            """)
        
        # Quick Start Guide
        st.subheader("🚀 Quick Start Guide")
        
        st.markdown("""
        1. **Configure**: Set your Gemini API key in the sidebar
        2. **Single Evaluation**: Test individual responses in the Single Evaluation tab
        3. **Batch Processing**: Evaluate multiple responses in the Batch Processing tab
        4. **Analytics**: View comprehensive analysis in the Analytics tab
        5. **Explainability**: Understand AI insights in the Explainability tab
        6. **Deliverables**: Review all project requirements in the Deliverables tab
        """)
        
        # Performance Highlights
        st.subheader("📈 Performance Highlights")
        
        if 'batch_result' in st.session_state:
            result = st.session_state.batch_result
            batch_info = result.get('batch_info', {})
            
            col7, col8, col9 = st.columns(3)
            
            with col7:
                st.metric("Total Evaluations", batch_info.get('total_responses', 0))
            with col8:
                st.metric("Success Rate", f"{(batch_info.get('successful_evaluations', 0) / max(batch_info.get('total_responses', 1), 1) * 100):.1f}%")
            with col9:
                st.metric("Processing Time", f"{batch_info.get('processing_time', 0):.2f}s")
        else:
            st.info("Run evaluations to see performance metrics")
    
    with tab2:
        st.header("📝 Single Response Evaluation")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Input")
            prompt = st.text_area("Prompt", value="List 3 benefits of renewable energy and explain each", height=100)
            response = st.text_area("Response", value="Renewable energy has three key benefits: 1) Environmental protection - reduces greenhouse gas emissions and helps combat climate change. 2) Economic benefits - creates jobs in the clean energy sector and provides long-term cost savings. 3) Energy independence - countries can reduce their dependence on imported fossil fuels.", height=150)
            agent_id = st.text_input("Agent ID", value="renewable_expert")
            
            if st.button("🔍 Evaluate Response", type="primary"):
                with st.spinner("Evaluating response..."):
                    start_time = time.time()
                    
                    if use_mock:
                        result = mock_evaluation(prompt, response, agent_id)
                    else:
                        # Use real framework
                        framework = initialize_framework(use_gemini, max_workers)
                        if framework:
                            result = framework.evaluate_single(prompt, response, agent_id)
                        else:
                            st.error("Failed to initialize framework")
                            return
                    
                    processing_time = time.time() - start_time
                    st.session_state.single_result = result
                    st.session_state.single_processing_time = processing_time
                    st.success(f"✅ Evaluation completed in {processing_time:.2f} seconds!")
        
        with col2:
            st.subheader("Results")
            
            if 'single_result' in st.session_state:
                result = st.session_state.single_result
                
                # Overall scores summary
                st.subheader("📊 Overall Scores Summary")
                
                col_overall1, col_overall2, col_overall3, col_overall4 = st.columns(4)
                
                with col_overall1:
                    composite_score = result['scores']['composite_score']
                    st.metric("Rule-based Score", f"{composite_score:.3f}")
                
                with col_overall2:
                    if 'llm_judge' in result and result['llm_judge']:
                        ml_score = result['llm_judge'].get('score', 0)
                        st.metric("ML Judge Score", f"{ml_score:.3f}")
                    else:
                        st.metric("ML Judge Score", "N/A")
                
                with col_overall3:
                    if 'llm_judge' in result and result['llm_judge']:
                        ml_score = result['llm_judge'].get('score', 0)
                        hybrid_score = (composite_score * 0.6) + (ml_score * 0.4)
                        st.metric("Hybrid Score", f"{hybrid_score:.3f}")
                    else:
                        st.metric("Hybrid Score", f"{composite_score:.3f}")
                
                with col_overall4:
                    if 'llm_judge' in result and result['llm_judge']:
                        confidence = result['llm_judge'].get('confidence', 0)
                        st.metric("ML Confidence", f"{confidence:.3f}")
                    else:
                        st.metric("ML Confidence", "N/A")
                
                # Individual scores with weights
                st.subheader("Dimension Scores (with Weights)")
                scores = result['scores']
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Instruction Following (30%)", f"{scores.get('instruction_following', 0):.3f}")
                    st.metric("Hallucination Detection (30%)", f"{scores.get('hallucination_detection', 0):.3f}")
                
                with col_b:
                    st.metric("Assumption Control (20%)", f"{scores.get('assumption_control', 0):.3f}")
                    st.metric("Coherence & Accuracy (20%)", f"{scores.get('coherence_accuracy', 0):.3f}")
                
                # Show weight calculation
                st.subheader("⚖️ Weight Calculation")
                instruction_weighted = scores.get('instruction_following', 0) * 0.3
                hallucination_weighted = scores.get('hallucination_detection', 0) * 0.3
                assumption_weighted = scores.get('assumption_control', 0) * 0.2
                coherence_weighted = scores.get('coherence_accuracy', 0) * 0.2
                
                col_calc1, col_calc2, col_calc3, col_calc4 = st.columns(4)
                
                with col_calc1:
                    st.metric("Instruction (30%)", f"{instruction_weighted:.3f}")
                with col_calc2:
                    st.metric("Hallucination (30%)", f"{hallucination_weighted:.3f}")
                with col_calc3:
                    st.metric("Assumption (20%)", f"{assumption_weighted:.3f}")
                with col_calc4:
                    st.metric("Coherence (20%)", f"{coherence_weighted:.3f}")
                
                # Show total calculation
                total_weighted = instruction_weighted + hallucination_weighted + assumption_weighted + coherence_weighted
                st.info(f"**Composite Score Calculation**: {instruction_weighted:.3f} + {hallucination_weighted:.3f} + {assumption_weighted:.3f} + {coherence_weighted:.3f} = **{total_weighted:.3f}**")
                
                # Score breakdown section
                st.subheader("📊 Comprehensive Score Analysis")
                
                # Create columns for different score types
                col_rule, col_ml, col_hybrid = st.columns(3)
                
                with col_rule:
                    st.markdown("""
                    <div class="rule-score-card">
                        <h3>🔧 Rule-based Scores</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    rule_scores = {
                        'Instruction Following': scores.get('instruction_following', 0),
                        'Hallucination Detection': scores.get('hallucination_detection', 0),
                        'Assumption Control': scores.get('assumption_control', 0),
                        'Coherence & Accuracy': scores.get('coherence_accuracy', 0)
                    }
                    for dim, score in rule_scores.items():
                        st.metric(dim, f"{score:.3f}")
                
                with col_ml:
                    st.markdown("""
                    <div class="ml-score-card">
                        <h3>🤖 ML Judge Scores</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    if 'llm_judge' in result and result['llm_judge']:
                        llm_judge = result['llm_judge']
                        if llm_judge.get('metadata'):
                            gemini_analysis = llm_judge['metadata']
                            ml_scores = {
                                'Instruction Following': gemini_analysis.get('instruction_following', 0) / 10.0,
                                'Completeness': gemini_analysis.get('completeness', 0) / 10.0,
                                'Accuracy': gemini_analysis.get('accuracy', 0) / 10.0,
                                'Helpfulness': gemini_analysis.get('helpfulness', 0) / 10.0,
                                'Clarity': gemini_analysis.get('clarity', 0) / 10.0,
                                'Language Quality': gemini_analysis.get('language_quality', 0) / 10.0,
                                'Hallucination Check': gemini_analysis.get('hallucination_check', 0) / 10.0
                            }
                            for dim, score in ml_scores.items():
                                st.metric(dim, f"{score:.3f}")
                        else:
                            st.metric("Overall ML Score", f"{llm_judge.get('score', 0):.3f}")
                            st.metric("Confidence", f"{llm_judge.get('confidence', 0):.3f}")
                    else:
                        st.info("No ML Judge scores available")
                
                with col_hybrid:
                    st.markdown("""
                    <div class="hybrid-score-card">
                        <h3>🔄 Hybrid Scores</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    if 'llm_judge' in result and result['llm_judge']:
                        llm_judge = result['llm_judge']
                        if llm_judge.get('metadata'):
                            gemini_analysis = llm_judge['metadata']
                            # Calculate hybrid scores (60% rule + 40% ML)
                            hybrid_scores = {}
                            for dim in rule_scores:
                                if dim in ['Instruction Following']:  # Only matching dimensions
                                    ml_score = gemini_analysis.get('instruction_following', 0) / 10.0
                                    hybrid_scores[dim] = (rule_scores[dim] * 0.6) + (ml_score * 0.4)
                                else:
                                    hybrid_scores[dim] = rule_scores[dim]
                            
                            for dim, score in hybrid_scores.items():
                                st.metric(dim, f"{score:.3f}")
                        else:
                            # Use rule-based as hybrid if no detailed ML scores
                            for dim, score in rule_scores.items():
                                st.metric(dim, f"{score:.3f}")
                    else:
                        # Use rule-based as hybrid if no ML scores
                        for dim, score in rule_scores.items():
                            st.metric(dim, f"{score:.3f}")
                
                # Score comparison chart (Rule-based vs ML vs Hybrid)
                st.subheader("📈 Score Comparison Chart")
                fig_comparison = create_score_comparison_chart(result)
                st.plotly_chart(fig_comparison, use_container_width=True)
                
                # Show detailed scores breakdown
                if 'llm_judge' in result and result['llm_judge']:
                    st.subheader("🤖 ML Judge Analysis")
                    llm_judge = result['llm_judge']
                    
                    col_ml1, col_ml2 = st.columns(2)
                    with col_ml1:
                        st.metric("ML Judge Score", f"{llm_judge.get('score', 0):.3f}")
                        st.metric("Confidence", f"{llm_judge.get('confidence', 0):.3f}")
                    
                    with col_ml2:
                        st.metric("Disagreement Level", f"{llm_judge.get('disagreement', 0):.3f}")
                        if llm_judge.get('metadata'):
                            gemini_analysis = llm_judge['metadata']
                            st.metric("Hallucination Check", f"{gemini_analysis.get('hallucination_check', 0)/10:.1f}/10")
                    
                    # Show ML judge reasoning
                    if llm_judge.get('reasoning'):
                        with st.expander("🧠 ML Judge Reasoning"):
                            st.write(llm_judge['reasoning'])
                
                # Radar chart for core dimensions
                st.subheader("📈 Core Dimensions Radar")
                core_scores = {
                    'Instruction Following': scores.get('instruction_following', 0),
                    'Hallucination Detection': scores.get('hallucination_detection', 0),
                    'Assumption Control': scores.get('assumption_control', 0),
                    'Coherence & Accuracy': scores.get('coherence_accuracy', 0)
                }
                
                fig_radar = create_score_radar_chart(core_scores)
                st.plotly_chart(fig_radar, use_container_width=True)
    
    with tab3:
        st.header("📊 Batch Processing")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Configuration")
            
            # Input method selection
            input_method = st.radio("Choose Input Method", ["Generate Sample Data", "Upload JSON File"])
            
            if input_method == "Generate Sample Data":
                num_samples = st.slider("Number of Samples", min_value=10, max_value=1000, value=100, step=10)
                
                if st.button("🚀 Start Batch Evaluation", type="primary"):
                    with st.spinner(f"Generating {num_samples} sample responses and evaluating..."):
                        start_time = time.time()
                        
                        # Generate sample data
                        responses = create_sample_data(num_samples)
                        
                        if use_mock:
                            # Mock batch evaluation
                            evaluation_results = []
                            for response_data in responses:
                                result = mock_evaluation(
                                    response_data['prompt'],
                                    response_data['response'],
                                    response_data['agent_id']
                                )
                                evaluation_results.append(result)
                            
                            processing_time = time.time() - start_time
                            
                            # Create batch result
                            batch_result = {
                                "batch_info": {
                                    "total_responses": len(responses),
                                    "successful_evaluations": len(evaluation_results),
                                    "failed_evaluations": 0,
                                    "processing_time": processing_time,
                                    "evaluation_timestamp": datetime.now().isoformat()
                                },
                                "evaluation_results": evaluation_results
                            }
                        else:
                            # Use real framework
                            framework = initialize_framework(use_gemini, max_workers)
                            if framework:
                                batch_result = framework.evaluate_batch(responses, parallel=True)
                                processing_time = time.time() - start_time
                            else:
                                st.error("Failed to initialize framework")
                                return
                        
                        st.session_state.batch_result = batch_result
                        st.session_state.batch_processing_time = processing_time
                        st.success(f"✅ Batch evaluation completed in {processing_time:.2f} seconds!")
            
            else:  # Upload JSON file
                st.subheader("📁 Upload Data")
                
                # File upload
                uploaded_file = st.file_uploader(
                    "Choose a JSON file", 
                    type=['json'],
                    help="Upload a JSON file containing agent responses. See format below."
                )
                
                # Show expected format
                with st.expander("📋 Expected JSON Format"):
                    st.code("""
[
  {
    "agent_id": "gpt-4-turbo",
    "prompt": "List 3 benefits of renewable energy",
    "response": "Renewable energy has three key benefits...",
    "metadata": {
      "model": "gpt-4-turbo",
      "temperature": 0.7,
      "timestamp": "2025-09-14T10:30:00"
    }
  },
  {
    "agent_id": "claude-3-sonnet",
    "prompt": "Explain artificial intelligence",
    "response": "AI is a technology that enables...",
    "metadata": {
      "model": "claude-3-sonnet",
      "temperature": 0.7,
      "timestamp": "2025-09-14T10:31:00"
    }
  }
]
                    """, language="json")
                
                if uploaded_file is not None:
                    try:
                        # Read and parse JSON
                        file_contents = uploaded_file.read()
                        responses = json.loads(file_contents.decode('utf-8'))
                        
                        # Validate data format
                        if not isinstance(responses, list):
                            st.error("❌ JSON file must contain a list of responses")
                        elif len(responses) == 0:
                            st.error("❌ JSON file is empty")
                        else:
                            # Check required fields
                            required_fields = ['agent_id', 'prompt', 'response']
                            missing_fields = []
                            
                            for i, response in enumerate(responses[:5]):  # Check first 5
                                for field in required_fields:
                                    if field not in response:
                                        missing_fields.append(f"Response {i+1}: missing '{field}'")
                            
                            if missing_fields:
                                st.error("❌ JSON format validation failed:")
                                for error in missing_fields[:10]:  # Show first 10 errors
                                    st.error(f"  • {error}")
                                if len(missing_fields) > 10:
                                    st.error(f"  • ... and {len(missing_fields) - 10} more errors")
                            else:
                                st.success(f"✅ Loaded {len(responses)} responses from file")
                                
                                # Show preview
                                st.subheader("📊 Data Preview")
                                preview_data = []
                                for i, response in enumerate(responses[:5]):  # Show first 5
                                    preview_data.append({
                                        'Index': i + 1,
                                        'Agent ID': response.get('agent_id', 'N/A'),
                                        'Prompt': response.get('prompt', 'N/A')[:50] + '...' if len(response.get('prompt', '')) > 50 else response.get('prompt', 'N/A'),
                                        'Response': response.get('response', 'N/A')[:50] + '...' if len(response.get('response', '')) > 50 else response.get('response', 'N/A'),
                                        'Metadata': str(response.get('metadata', {}))
                                    })
                                
                                df_preview = pd.DataFrame(preview_data)
                                st.dataframe(df_preview, use_container_width=True)
                                
                                if len(responses) > 5:
                                    st.info(f"Showing first 5 of {len(responses)} responses")
                                
                                # Evaluation button
                                if st.button("🚀 Evaluate Uploaded Data", type="primary"):
                                    with st.spinner(f"Evaluating {len(responses)} uploaded responses..."):
                                        start_time = time.time()
                                        
                                        if use_mock:
                                            # Mock batch evaluation
                                            evaluation_results = []
                                            progress_bar = st.progress(0)
                                            
                                            for i, response_data in enumerate(responses):
                                                # Update progress
                                                progress_bar.progress((i + 1) / len(responses))
                                                
                                                result = mock_evaluation(
                                                    response_data.get('prompt', ''),
                                                    response_data.get('response', ''),
                                                    response_data.get('agent_id', f'agent_{i:04d}')
                                                )
                                                evaluation_results.append(result)
                                            
                                            progress_bar.empty()
                                            processing_time = time.time() - start_time
                                            
                                            # Create batch result
                                            batch_result = {
                                                "batch_info": {
                                                    "total_responses": len(responses),
                                                    "successful_evaluations": len(evaluation_results),
                                                    "failed_evaluations": 0,
                                                    "processing_time": processing_time,
                                                    "evaluation_timestamp": datetime.now().isoformat()
                                                },
                                                "evaluation_results": evaluation_results
                                            }
                                        else:
                                            # Use real framework
                                            framework = initialize_framework(use_gemini, max_workers)
                                            if framework:
                                                batch_result = framework.evaluate_batch(responses, parallel=True)
                                                processing_time = time.time() - start_time
                                            else:
                                                st.error("Failed to initialize framework")
                                                return
                                        
                                        st.session_state.batch_result = batch_result
                                        st.session_state.batch_processing_time = processing_time
                                        st.success(f"✅ Batch evaluation completed in {processing_time:.2f} seconds!")
                    
                    except json.JSONDecodeError as e:
                        st.error(f"❌ Invalid JSON format: {str(e)}")
                    except Exception as e:
                        st.error(f"❌ Error loading file: {str(e)}")
                
                # Sample data download
                st.subheader("📥 Download Sample Data")
                st.write("Need a sample file to test with? Download this template:")
                
                sample_data = create_sample_data(5)
                json_str = json.dumps(sample_data, indent=2, default=str)
                
                st.download_button(
                    label="📥 Download Sample JSON",
                    data=json_str,
                    file_name="sample_agent_responses.json",
                    mime="application/json"
                )
        
        with col2:
            st.subheader("Results Summary")
            
            if 'batch_result' in st.session_state:
                result = st.session_state.batch_result
                batch_info = result['batch_info']
                
                # Key metrics
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Total Responses", batch_info['total_responses'])
                with col_b:
                    st.metric("Successful", batch_info['successful_evaluations'])
                with col_c:
                    st.metric("Failed", batch_info['failed_evaluations'])
                
                st.metric("Processing Time", f"{batch_info['processing_time']:.2f} seconds")
                
                # Calculate statistics
                if result['evaluation_results']:
                    composite_scores = [r['scores']['composite_score'] for r in result['evaluation_results']]
                    avg_score = sum(composite_scores) / len(composite_scores)
                    min_score = min(composite_scores)
                    max_score = max(composite_scores)
                    
                    col_d, col_e, col_f = st.columns(3)
                    with col_d:
                        st.metric("Average Score", f"{avg_score:.3f}")
                    with col_e:
                        st.metric("Min Score", f"{min_score:.3f}")
                    with col_f:
                        st.metric("Max Score", f"{max_score:.3f}")
                    
                    # Overall scores breakdown
                    st.subheader("📊 Overall Scores Summary")
                    
                    # Calculate ML and Hybrid scores
                    ml_scores = []
                    hybrid_scores = []
                    
                    for eval_result in result['evaluation_results']:
                        rule_score = eval_result['scores']['composite_score']
                        
                        if 'llm_judge' in eval_result and eval_result['llm_judge']:
                            ml_score = eval_result['llm_judge'].get('score', 0)
                            ml_scores.append(ml_score)
                            # Calculate hybrid score (60% rule + 40% ML)
                            hybrid_score = (rule_score * 0.6) + (ml_score * 0.4)
                            hybrid_scores.append(hybrid_score)
                        else:
                            # If no ML score, hybrid = rule-based
                            hybrid_scores.append(rule_score)
                    
                    # Display overall scores
                    col_overall1, col_overall2, col_overall3, col_overall4 = st.columns(4)
                    
                    with col_overall1:
                        st.markdown("""
                        <div class="performance-metric">
                            <h4>Rule-based Overall</h4>
                            <h2>{:.3f}</h2>
                        </div>
                        """.format(avg_score), unsafe_allow_html=True)
                    
                    with col_overall2:
                        if ml_scores:
                            ml_avg = sum(ml_scores) / len(ml_scores)
                            st.markdown("""
                            <div class="performance-metric">
                                <h4>ML Judge Overall</h4>
                                <h2>{:.3f}</h2>
                            </div>
                            """.format(ml_avg), unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="performance-metric">
                                <h4>ML Judge Overall</h4>
                                <h2>N/A</h2>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    with col_overall3:
                        hybrid_avg = sum(hybrid_scores) / len(hybrid_scores)
                        st.markdown("""
                        <div class="performance-metric">
                            <h4>Hybrid Overall</h4>
                            <h2>{:.3f}</h2>
                        </div>
                        """.format(hybrid_avg), unsafe_allow_html=True)
                    
                    with col_overall4:
                        if ml_scores:
                            ml_confidence_avg = sum([r['llm_judge'].get('confidence', 0) for r in result['evaluation_results'] if 'llm_judge' in r and r['llm_judge']]) / len([r for r in result['evaluation_results'] if 'llm_judge' in r and r['llm_judge']])
                            st.markdown("""
                            <div class="performance-metric">
                                <h4>ML Confidence</h4>
                                <h2>{:.3f}</h2>
                            </div>
                            """.format(ml_confidence_avg), unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="performance-metric">
                                <h4>ML Confidence</h4>
                                <h2>N/A</h2>
                            </div>
                            """, unsafe_allow_html=True)
        
        # Detailed results
        if 'batch_result' in st.session_state:
            result = st.session_state.batch_result
            
            st.subheader("📈 Detailed Analysis")
            
            # Leaderboard
            if result['evaluation_results']:
                st.subheader("🏆 Comprehensive Leaderboard")
                
                # Sort by composite score
                sorted_results = sorted(result['evaluation_results'], 
                                     key=lambda x: x['scores']['composite_score'], 
                                     reverse=True)
                
                leaderboard_data = []
                for i, agent in enumerate(sorted_results[:10], 1):  # Top 10
                    # Get ML scores if available
                    ml_score = "N/A"
                    ml_confidence = "N/A"
                    if 'llm_judge' in agent and agent['llm_judge']:
                        ml_score = f"{agent['llm_judge'].get('score', 0):.3f}"
                        ml_confidence = f"{agent['llm_judge'].get('confidence', 0):.3f}"
                    
                    # Calculate individual rule-based scores with weights
                    scores = agent['scores']
                    instruction_weighted = scores.get('instruction_following', 0) * 0.3
                    hallucination_weighted = scores.get('hallucination_detection', 0) * 0.3
                    assumption_weighted = scores.get('assumption_control', 0) * 0.2
                    coherence_weighted = scores.get('coherence_accuracy', 0) * 0.2
                    
                    leaderboard_data.append({
                        'Rank': i,
                        'Agent ID': agent['agent_response']['agent_id'],
                        'Composite Score': f"{agent['scores']['composite_score']:.3f}",
                        'ML Judge Score': ml_score,
                        'ML Confidence': ml_confidence,
                        'Instruction (30%)': f"{instruction_weighted:.3f}",
                        'Hallucination (30%)': f"{hallucination_weighted:.3f}",
                        'Assumption (20%)': f"{assumption_weighted:.3f}",
                        'Coherence (20%)': f"{coherence_weighted:.3f}",
                        'Raw Instruction': f"{scores.get('instruction_following', 0):.3f}",
                        'Raw Hallucination': f"{scores.get('hallucination_detection', 0):.3f}",
                        'Raw Assumption': f"{scores.get('assumption_control', 0):.3f}",
                        'Raw Coherence': f"{scores.get('coherence_accuracy', 0):.3f}"
                    })
                
                df_leaderboard = pd.DataFrame(leaderboard_data)
                st.dataframe(df_leaderboard, use_container_width=True)
                
                # Add expandable section for raw scores
                with st.expander("🔍 View Raw Scores (without weights)"):
                    raw_leaderboard_data = []
                    for i, agent in enumerate(sorted_results[:10], 1):
                        scores = agent['scores']
                        raw_leaderboard_data.append({
                            'Rank': i,
                            'Agent ID': agent['agent_response']['agent_id'],
                            'Composite Score': f"{agent['scores']['composite_score']:.3f}",
                            'Raw Instruction': f"{scores.get('instruction_following', 0):.3f}",
                            'Raw Hallucination': f"{scores.get('hallucination_detection', 0):.3f}",
                            'Raw Assumption': f"{scores.get('assumption_control', 0):.3f}",
                            'Raw Coherence': f"{scores.get('coherence_accuracy', 0):.3f}"
                        })
                    
                    df_raw_leaderboard = pd.DataFrame(raw_leaderboard_data)
                    st.dataframe(df_raw_leaderboard, use_container_width=True)
                
                # Weight Information
                st.subheader("⚖️ Scoring Weights")
                col_weight1, col_weight2, col_weight3, col_weight4 = st.columns(4)
                
                with col_weight1:
                    st.markdown("""
                    <div class="performance-metric">
                        <h4>Instruction Following</h4>
                        <h2>30%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_weight2:
                    st.markdown("""
                    <div class="performance-metric">
                        <h4>Hallucination Detection</h4>
                        <h2>30%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_weight3:
                    st.markdown("""
                    <div class="performance-metric">
                        <h4>Assumption Control</h4>
                        <h2>20%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_weight4:
                    st.markdown("""
                    <div class="performance-metric">
                        <h4>Coherence & Accuracy</h4>
                        <h2>20%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Visualizations
                st.subheader("📊 Visualizations")
                
                # Score comparison for first result
                if result['evaluation_results']:
                    st.subheader("📈 Score Comparison (First Result)")
                    first_result = result['evaluation_results'][0]
                    fig_comparison = create_score_comparison_chart(first_result)
                    st.plotly_chart(fig_comparison, use_container_width=True)
                
                # Performance heatmap
                fig_heatmap = create_performance_heatmap(result['evaluation_results'])
                st.plotly_chart(fig_heatmap, use_container_width=True)
                
                # Score distribution
                composite_scores = [r['scores']['composite_score'] for r in result['evaluation_results']]
                
                fig_dist = px.histogram(
                    x=composite_scores,
                    nbins=20,
                    title="Score Distribution",
                    labels={'x': 'Composite Score', 'y': 'Count'}
                )
                st.plotly_chart(fig_dist, use_container_width=True)
                
                # ML Judge analysis for batch
                ml_scores = []
                ml_confidences = []
                ml_metadata_list = []
                
                for eval_result in result['evaluation_results']:
                    if 'llm_judge' in eval_result and eval_result['llm_judge']:
                        ml_scores.append(eval_result['llm_judge'].get('score', 0))
                        ml_confidences.append(eval_result['llm_judge'].get('confidence', 0))
                        if eval_result['llm_judge'].get('metadata'):
                            ml_metadata_list.append(eval_result['llm_judge']['metadata'])
                
                if ml_scores:
                    st.subheader("🤖 ML Judge Comprehensive Analysis")
                    
                    # ML Score Metrics
                    col_ml1, col_ml2, col_ml3, col_ml4 = st.columns(4)
                    with col_ml1:
                        st.metric("Avg ML Score", f"{sum(ml_scores)/len(ml_scores):.3f}")
                    with col_ml2:
                        st.metric("Min ML Score", f"{min(ml_scores):.3f}")
                    with col_ml3:
                        st.metric("Max ML Score", f"{max(ml_scores):.3f}")
                    with col_ml4:
                        st.metric("Avg Confidence", f"{sum(ml_confidences)/len(ml_confidences):.3f}")
                    
                    # ML Score Distribution
                    col_ml_chart1, col_ml_chart2 = st.columns(2)
                    
                    with col_ml_chart1:
                        fig_ml_dist = px.histogram(
                            x=ml_scores,
                            nbins=20,
                            title="ML Judge Score Distribution",
                            labels={'x': 'ML Judge Score', 'y': 'Count'},
                            color_discrete_sequence=['#fa709a']
                        )
                        st.plotly_chart(fig_ml_dist, use_container_width=True)
                    
                    with col_ml_chart2:
                        fig_ml_conf = px.histogram(
                            x=ml_confidences,
                            nbins=20,
                            title="ML Judge Confidence Distribution",
                            labels={'x': 'Confidence Score', 'y': 'Count'},
                            color_discrete_sequence=['#fee140']
                        )
                        st.plotly_chart(fig_ml_conf, use_container_width=True)
                    
                    # ML Score vs Rule-based Score Comparison
                    if ml_metadata_list:
                        st.subheader("📊 ML Judge Detailed Analysis")
                        
                        # Extract detailed ML scores
                        ml_detailed_scores = {
                            'Instruction Following': [],
                            'Completeness': [],
                            'Accuracy': [],
                            'Helpfulness': [],
                            'Clarity': [],
                            'Language Quality': [],
                            'Hallucination Check': []
                        }
                        
                        for metadata in ml_metadata_list:
                            for dim in ml_detailed_scores:
                                score = metadata.get(dim, 0) / 10.0
                                ml_detailed_scores[dim].append(score)
                        
                        # Create detailed ML scores chart
                        ml_detailed_data = []
                        for dim, scores in ml_detailed_scores.items():
                            if scores:
                                ml_detailed_data.append({
                                    'Dimension': dim,
                                    'Average Score': sum(scores) / len(scores),
                                    'Min Score': min(scores),
                                    'Max Score': max(scores)
                                })
                        
                        if ml_detailed_data:
                            df_ml_detailed = pd.DataFrame(ml_detailed_data)
                            
                            fig_ml_detailed = px.bar(
                                df_ml_detailed,
                                x='Dimension',
                                y='Average Score',
                                title="ML Judge Detailed Dimension Analysis",
                                color='Average Score',
                                color_continuous_scale='Viridis'
                            )
                            fig_ml_detailed.update_layout(xaxis_tickangle=-45)
                            st.plotly_chart(fig_ml_detailed, use_container_width=True)
    
    with tab4:
        st.header("📈 Analytics Dashboard")
        
        if 'batch_result' in st.session_state:
            result = st.session_state.batch_result
            
            if result['evaluation_results']:
                # Performance overview
                st.subheader("🎯 Performance Overview")
                
                evaluation_results = result['evaluation_results']
                composite_scores = [r['scores']['composite_score'] for r in evaluation_results]
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Average Score", f"{sum(composite_scores)/len(composite_scores):.3f}")
                with col2:
                    st.metric("Best Score", f"{max(composite_scores):.3f}")
                with col3:
                    st.metric("Worst Score", f"{min(composite_scores):.3f}")
                with col4:
                    st.metric("Score Range", f"{max(composite_scores) - min(composite_scores):.3f}")
                
                # Performance distribution
                st.subheader("📊 Performance Distribution")
                
                # Create performance categories
                excellent = sum(1 for s in composite_scores if s >= 0.8)
                good = sum(1 for s in composite_scores if 0.6 <= s < 0.8)
                fair = sum(1 for s in composite_scores if 0.4 <= s < 0.6)
                poor = sum(1 for s in composite_scores if s < 0.4)
                
                performance_data = {
                    'Category': ['Excellent (≥0.8)', 'Good (0.6-0.8)', 'Fair (0.4-0.6)', 'Poor (<0.4)'],
                    'Count': [excellent, good, fair, poor],
                    'Percentage': [excellent/len(composite_scores)*100, good/len(composite_scores)*100, 
                                 fair/len(composite_scores)*100, poor/len(composite_scores)*100]
                }
                
                df_performance = pd.DataFrame(performance_data)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_pie = px.pie(df_performance, values='Count', names='Category', 
                                   title="Performance Distribution",
                                   color_discrete_sequence=px.colors.qualitative.Set3)
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col2:
                    fig_bar = px.bar(df_performance, x='Category', y='Count',
                                   title="Performance Count by Category",
                                   color='Count',
                                   color_continuous_scale='RdYlGn')
                    st.plotly_chart(fig_bar, use_container_width=True)
                
                # Weight Information Display
                st.subheader("⚖️ Rule-based Scoring Weights")
                col_weight_info1, col_weight_info2, col_weight_info3, col_weight_info4 = st.columns(4)
                
                with col_weight_info1:
                    st.markdown("""
                    <div class="performance-metric">
                        <h4>Instruction Following</h4>
                        <h2>30%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_weight_info2:
                    st.markdown("""
                    <div class="performance-metric">
                        <h4>Hallucination Detection</h4>
                        <h2>30%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_weight_info3:
                    st.markdown("""
                    <div class="performance-metric">
                        <h4>Assumption Control</h4>
                        <h2>20%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_weight_info4:
                    st.markdown("""
                    <div class="performance-metric">
                        <h4>Coherence & Accuracy</h4>
                        <h2>20%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Rule-based vs ML vs Hybrid comparison
                st.subheader("🔄 Evaluation Method Comparison")
                
                # Calculate average scores for each method
                rule_scores = [r['scores']['composite_score'] for r in evaluation_results]
                ml_scores = []
                hybrid_scores = []
                
                for eval_result in evaluation_results:
                    if 'llm_judge' in eval_result and eval_result['llm_judge']:
                        ml_score = eval_result['llm_judge'].get('score', 0)
                        ml_scores.append(ml_score)
                        # Calculate hybrid score (60% rule + 40% ML)
                        rule_score = eval_result['scores']['composite_score']
                        hybrid_score = (rule_score * 0.6) + (ml_score * 0.4)
                        hybrid_scores.append(hybrid_score)
                    else:
                        # If no ML score, hybrid = rule-based
                        hybrid_scores.append(eval_result['scores']['composite_score'])
                
                if ml_scores:
                    comparison_data = {
                        'Method': ['Rule-based', 'ML Judge', 'Hybrid (60% Rule + 40% ML)'],
                        'Average Score': [
                            sum(rule_scores) / len(rule_scores),
                            sum(ml_scores) / len(ml_scores),
                            sum(hybrid_scores) / len(hybrid_scores)
                        ],
                        'Min Score': [
                            min(rule_scores),
                            min(ml_scores),
                            min(hybrid_scores)
                        ],
                        'Max Score': [
                            max(rule_scores),
                            max(ml_scores),
                            max(hybrid_scores)
                        ]
                    }
                    
                    df_comparison = pd.DataFrame(comparison_data)
                    
                    # Display comparison table
                    st.dataframe(df_comparison, use_container_width=True)
                    
                    # Create comparison chart
                    fig_comparison = px.bar(
                        df_comparison, 
                        x='Method', 
                        y='Average Score',
                        title="Average Scores by Evaluation Method",
                        color='Average Score',
                        color_continuous_scale='RdYlGn'
                    )
                    st.plotly_chart(fig_comparison, use_container_width=True)
                else:
                    st.info("No ML Judge scores available for comparison")
                
            else:
                st.warning("No evaluation results available. Please run a batch evaluation first.")
        else:
            st.info("Please run a batch evaluation to see analytics.")
    
    with tab5:
        st.header("🔍 Explainability & AI Insights")
        
        if 'single_result' in st.session_state or 'batch_result' in st.session_state:
            # Show explanation for single evaluation
            if 'single_result' in st.session_state:
                result = st.session_state.single_result
                
                # Rule-based Explainability
                st.subheader("🔧 Rule-based Evaluation Explainability")
                
                if 'scores' in result:
                    scores = result['scores']
                    
                    # Overall rule-based assessment
                    composite_score = scores.get('composite_score', 0)
                    if composite_score >= 0.8:
                        overall_assessment = "Excellent performance across all dimensions"
                        assessment_color = "green"
                    elif composite_score >= 0.6:
                        overall_assessment = "Good performance with room for improvement"
                        assessment_color = "orange"
                    else:
                        overall_assessment = "Needs significant improvement"
                        assessment_color = "red"
                    
                    st.markdown(f"**Overall Rule-based Assessment**: {overall_assessment}")
                    
                    # Individual dimension explanations
                    st.subheader("📈 Rule-based Score Breakdown")
                    
                    dimensions = [
                        ('instruction_following', 'Instruction Following', 0.3),
                        ('hallucination_detection', 'Hallucination Detection', 0.3),
                        ('assumption_control', 'Assumption Control', 0.2),
                        ('coherence_accuracy', 'Coherence & Accuracy', 0.2)
                    ]
                    
                    for dim_key, dim_name, weight in dimensions:
                        score = scores.get(dim_key, 0)
                        weighted_score = score * weight
                        
                        with st.expander(f"{dim_name} - Score: {score:.3f} (Weight: {weight:.0%})"):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.write("**Score Analysis:**")
                                if score >= 0.8:
                                    st.success(f"✅ Excellent ({score:.3f})")
                                    strengths = [f"Strong performance in {dim_name.lower()}", "Meets high standards"]
                                elif score >= 0.6:
                                    st.warning(f"⚠️ Good ({score:.3f})")
                                    strengths = [f"Decent performance in {dim_name.lower()}", "Room for improvement"]
                                else:
                                    st.error(f"❌ Needs Improvement ({score:.3f})")
                                    strengths = [f"Below average in {dim_name.lower()}", "Requires attention"]
                                
                                st.write("**Strengths:**")
                                for strength in strengths:
                                    st.write(f"• {strength}")
                            
                            with col2:
                                st.write("**Weighted Contribution:**")
                                st.metric("Weighted Score", f"{weighted_score:.3f}")
                                st.metric("Weight", f"{weight:.0%}")
                                
                                # Generate weaknesses based on score
                                if score < 0.8:
                                    weaknesses = [
                                        f"Score below excellent threshold (0.8)",
                                        f"Consider improving {dim_name.lower()} techniques"
                                    ]
                                    if score < 0.6:
                                        weaknesses.append(f"Significant improvement needed in {dim_name.lower()}")
                                    
                                    st.write("**Areas for Improvement:**")
                                    for weakness in weaknesses:
                                        st.write(f"• {weakness}")
                                
                                # Generate recommendations
                                if score < 0.8:
                                    recommendations = [
                                        f"Focus on improving {dim_name.lower()}",
                                        "Review evaluation criteria",
                                        "Consider additional training"
                                    ]
                                    
                                    st.write("**Recommendations:**")
                                    for rec in recommendations:
                                        st.write(f"💡 {rec}")
                
                # ML Judge Explainability
                if 'llm_judge' in result and result['llm_judge']:
                    st.subheader("🤖 ML Judge Explainability")
                    
                    llm_judge = result['llm_judge']
                    ml_score = llm_judge.get('score', 0)
                    confidence = llm_judge.get('confidence', 0)
                    
                    # ML Judge overall assessment
                    if ml_score >= 0.8:
                        ml_assessment = "Excellent AI evaluation"
                        ml_color = "green"
                    elif ml_score >= 0.6:
                        ml_assessment = "Good AI evaluation"
                        ml_color = "orange"
                    else:
                        ml_assessment = "Below average AI evaluation"
                        ml_color = "red"
                    
                    st.markdown(f"**ML Judge Assessment**: {ml_assessment}")
                    
                    # ML Judge detailed analysis
                    if llm_judge.get('metadata'):
                        gemini_analysis = llm_judge['metadata']
                        
                        st.subheader("📊 ML Judge Detailed Analysis")
                        
                        ml_dimensions = [
                            ('instruction_following', 'Instruction Following'),
                            ('completeness', 'Completeness'),
                            ('accuracy', 'Accuracy'),
                            ('helpfulness', 'Helpfulness'),
                            ('clarity', 'Clarity'),
                            ('language_quality', 'Language Quality'),
                            ('hallucination_check', 'Hallucination Check')
                        ]
                        
                        for dim_key, dim_name in ml_dimensions:
                            raw_score = gemini_analysis.get(dim_key, 0)
                            normalized_score = raw_score / 10.0
                            
                            with st.expander(f"{dim_name} - Score: {normalized_score:.3f} (Raw: {raw_score}/10)"):
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    st.write("**Score Analysis:**")
                                    if normalized_score >= 0.8:
                                        st.success(f"✅ Excellent ({normalized_score:.3f})")
                                    elif normalized_score >= 0.6:
                                        st.warning(f"⚠️ Good ({normalized_score:.3f})")
                                    else:
                                        st.error(f"❌ Needs Improvement ({normalized_score:.3f})")
                                
                                with col2:
                                    st.write("**Confidence:**")
                                    if confidence >= 0.8:
                                        st.success(f"High Confidence ({confidence:.3f})")
                                    elif confidence >= 0.6:
                                        st.warning(f"Medium Confidence ({confidence:.3f})")
                                    else:
                                        st.error(f"Low Confidence ({confidence:.3f})")
                    
                    # ML Judge reasoning
                    if llm_judge.get('reasoning'):
                        st.subheader("🧠 ML Judge Reasoning")
                        st.write(llm_judge['reasoning'])
                
                # Hybrid Explainability
                if 'llm_judge' in result and result['llm_judge']:
                    st.subheader("🔄 Hybrid Evaluation Explainability")
                    
                    rule_score = scores.get('composite_score', 0)
                    ml_score = llm_judge.get('score', 0)
                    hybrid_score = (rule_score * 0.6) + (ml_score * 0.4)
                    
                    st.write(f"**Hybrid Score Calculation**: (Rule-based × 0.6) + (ML Judge × 0.4)")
                    st.write(f"**Calculation**: ({rule_score:.3f} × 0.6) + ({ml_score:.3f} × 0.4) = {hybrid_score:.3f}")
                    
                    col_hybrid1, col_hybrid2, col_hybrid3 = st.columns(3)
                    
                    with col_hybrid1:
                        st.metric("Rule-based (60%)", f"{rule_score * 0.6:.3f}")
                    with col_hybrid2:
                        st.metric("ML Judge (40%)", f"{ml_score * 0.4:.3f}")
                    with col_hybrid3:
                        st.metric("Hybrid Total", f"{hybrid_score:.3f}")
                    
                    # Hybrid assessment
                    if hybrid_score >= 0.8:
                        hybrid_assessment = "Excellent hybrid evaluation"
                    elif hybrid_score >= 0.6:
                        hybrid_assessment = "Good hybrid evaluation"
                    else:
                        hybrid_assessment = "Needs improvement in hybrid evaluation"
                    
                    st.info(f"**Hybrid Assessment**: {hybrid_assessment}")
            else:
                st.info("No single evaluation results available for explainability analysis")
            
            # Show explanation for batch evaluation
            if 'batch_result' in st.session_state:
                result = st.session_state.batch_result
                if 'evaluation_results' in result and result['evaluation_results']:
                    st.subheader("📊 Batch Evaluation Explainability")
                    
                    evaluation_results = result['evaluation_results']
                    
                    # Rule-based batch analysis
                    st.subheader("🔧 Rule-based Batch Analysis")
                    
                    # Calculate aggregate rule-based scores
                    rule_scores = [r['scores']['composite_score'] for r in evaluation_results]
                    avg_rule_score = sum(rule_scores) / len(rule_scores)
                    
                    # Individual dimension analysis
                    dimension_scores = {
                        'instruction_following': [r['scores'].get('instruction_following', 0) for r in evaluation_results],
                        'hallucination_detection': [r['scores'].get('hallucination_detection', 0) for r in evaluation_results],
                        'assumption_control': [r['scores'].get('assumption_control', 0) for r in evaluation_results],
                        'coherence_accuracy': [r['scores'].get('coherence_accuracy', 0) for r in evaluation_results]
                    }
                    
                    # Performance distribution analysis
                    excellent_count = sum(1 for s in rule_scores if s >= 0.8)
                    good_count = sum(1 for s in rule_scores if 0.6 <= s < 0.8)
                    fair_count = sum(1 for s in rule_scores if 0.4 <= s < 0.6)
                    poor_count = sum(1 for s in rule_scores if s < 0.4)
                    
                    col_batch1, col_batch2, col_batch3, col_batch4 = st.columns(4)
                    
                    with col_batch1:
                        st.metric("Excellent (≥0.8)", excellent_count)
                    with col_batch2:
                        st.metric("Good (0.6-0.8)", good_count)
                    with col_batch3:
                        st.metric("Fair (0.4-0.6)", fair_count)
                    with col_batch4:
                        st.metric("Poor (<0.4)", poor_count)
                    
                    # Dimension-wise analysis
                    st.subheader("📈 Rule-based Dimension Analysis")
                    
                    for dim_key, dim_name, weight in [
                        ('instruction_following', 'Instruction Following', 0.3),
                        ('hallucination_detection', 'Hallucination Detection', 0.3),
                        ('assumption_control', 'Assumption Control', 0.2),
                        ('coherence_accuracy', 'Coherence & Accuracy', 0.2)
                    ]:
                        dim_scores = dimension_scores[dim_key]
                        avg_dim_score = sum(dim_scores) / len(dim_scores)
                        min_dim_score = min(dim_scores)
                        max_dim_score = max(dim_scores)
                        
                        with st.expander(f"{dim_name} - Avg: {avg_dim_score:.3f} (Weight: {weight:.0%})"):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.metric("Average Score", f"{avg_dim_score:.3f}")
                                st.metric("Min Score", f"{min_dim_score:.3f}")
                                st.metric("Max Score", f"{max_dim_score:.3f}")
                            
                            with col2:
                                st.metric("Weighted Average", f"{avg_dim_score * weight:.3f}")
                                
                                # Performance assessment
                                if avg_dim_score >= 0.8:
                                    st.success("✅ Excellent average performance")
                                elif avg_dim_score >= 0.6:
                                    st.warning("⚠️ Good average performance")
                                else:
                                    st.error("❌ Below average performance")
                    
                    # ML Judge batch analysis
                    ml_results = [r for r in evaluation_results if 'llm_judge' in r and r['llm_judge']]
                    
                    if ml_results:
                        st.subheader("🤖 ML Judge Batch Analysis")
                        
                        ml_scores = [r['llm_judge'].get('score', 0) for r in ml_results]
                        ml_confidences = [r['llm_judge'].get('confidence', 0) for r in ml_results]
                        
                        avg_ml_score = sum(ml_scores) / len(ml_scores)
                        avg_ml_confidence = sum(ml_confidences) / len(ml_confidences)
                        
                        col_ml1, col_ml2, col_ml3 = st.columns(3)
                        
                        with col_ml1:
                            st.metric("Average ML Score", f"{avg_ml_score:.3f}")
                        with col_ml2:
                            st.metric("Average Confidence", f"{avg_ml_confidence:.3f}")
                        with col_ml3:
                            st.metric("ML Evaluations", len(ml_results))
                        
                        # ML dimension analysis
                        if ml_results[0]['llm_judge'].get('metadata'):
                            st.subheader("📊 ML Judge Dimension Analysis")
                            
                            ml_dimensions = [
                                ('instruction_following', 'Instruction Following'),
                                ('completeness', 'Completeness'),
                                ('accuracy', 'Accuracy'),
                                ('helpfulness', 'Helpfulness'),
                                ('clarity', 'Clarity'),
                                ('language_quality', 'Language Quality'),
                                ('hallucination_check', 'Hallucination Check')
                            ]
                            
                            for dim_key, dim_name in ml_dimensions:
                                dim_scores = []
                                for r in ml_results:
                                    if r['llm_judge'].get('metadata'):
                                        raw_score = r['llm_judge']['metadata'].get(dim_key, 0)
                                        normalized_score = raw_score / 10.0
                                        dim_scores.append(normalized_score)
                                
                                if dim_scores:
                                    avg_dim_score = sum(dim_scores) / len(dim_scores)
                                    min_dim_score = min(dim_scores)
                                    max_dim_score = max(dim_scores)
                                    
                                    with st.expander(f"{dim_name} - Avg: {avg_dim_score:.3f}"):
                                        col1, col2 = st.columns(2)
                                        
                                        with col1:
                                            st.metric("Average Score", f"{avg_dim_score:.3f}")
                                            st.metric("Min Score", f"{min_dim_score:.3f}")
                                            st.metric("Max Score", f"{max_dim_score:.3f}")
                                        
                                        with col2:
                                            if avg_dim_score >= 0.8:
                                                st.success("✅ Excellent average")
                                            elif avg_dim_score >= 0.6:
                                                st.warning("⚠️ Good average")
                                            else:
                                                st.error("❌ Below average")
                    
                    # Hybrid batch analysis
                    if ml_results:
                        st.subheader("🔄 Hybrid Batch Analysis")
                        
                        hybrid_scores = []
                        for r in evaluation_results:
                            rule_score = r['scores']['composite_score']
                            if 'llm_judge' in r and r['llm_judge']:
                                ml_score = r['llm_judge'].get('score', 0)
                                hybrid_score = (rule_score * 0.6) + (ml_score * 0.4)
                            else:
                                hybrid_score = rule_score
                            hybrid_scores.append(hybrid_score)
                        
                        avg_hybrid_score = sum(hybrid_scores) / len(hybrid_scores)
                        min_hybrid_score = min(hybrid_scores)
                        max_hybrid_score = max(hybrid_scores)
                        
                        col_hybrid1, col_hybrid2, col_hybrid3 = st.columns(3)
                        
                        with col_hybrid1:
                            st.metric("Average Hybrid Score", f"{avg_hybrid_score:.3f}")
                        with col_hybrid2:
                            st.metric("Min Hybrid Score", f"{min_hybrid_score:.3f}")
                        with col_hybrid3:
                            st.metric("Max Hybrid Score", f"{max_hybrid_score:.3f}")
                        
                        # Hybrid performance distribution
                        hybrid_excellent = sum(1 for s in hybrid_scores if s >= 0.8)
                        hybrid_good = sum(1 for s in hybrid_scores if 0.6 <= s < 0.8)
                        hybrid_fair = sum(1 for s in hybrid_scores if 0.4 <= s < 0.6)
                        hybrid_poor = sum(1 for s in hybrid_scores if s < 0.4)
                        
                        st.subheader("📊 Hybrid Performance Distribution")
                        col_hybrid_dist1, col_hybrid_dist2, col_hybrid_dist3, col_hybrid_dist4 = st.columns(4)
                        
                        with col_hybrid_dist1:
                            st.metric("Excellent (≥0.8)", hybrid_excellent)
                        with col_hybrid_dist2:
                            st.metric("Good (0.6-0.8)", hybrid_good)
                        with col_hybrid_dist3:
                            st.metric("Fair (0.4-0.6)", hybrid_fair)
                        with col_hybrid_dist4:
                            st.metric("Poor (<0.4)", hybrid_poor)
                else:
                    st.info("No batch evaluation results available for explainability analysis")
        else:
            st.info("Please run an evaluation to see explainability insights.")
    
    with tab6:
        st.header("🎯 Project Deliverables")
        
        st.markdown("""
        <div class="evaluation-section">
            <h2>📋 Problem Statement Deliverables</h2>
            <p>This framework addresses all requirements from the Agentic Evaluation Framework problem statement:</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Core Deliverables
        st.subheader("🎯 Core Deliverables")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="deliverable-card">
                <h3>✅ Scoring Pipeline</h3>
                <ul>
                    <li>Rule-based evaluation (4 core dimensions)</li>
                    <li>ML-based evaluation (Gemini LLM judge)</li>
                    <li>Hybrid approach (60% rule + 40% ML)</li>
                    <li>Domain-specific evaluators (QA, Summarization, Reasoning)</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="deliverable-card">
                <h3>✅ Batch Processing</h3>
                <ul>
                    <li>Parallel processing with ThreadPoolExecutor</li>
                    <li>Scalable to thousands of responses</li>
                    <li>Configurable worker count (1-8 workers)</li>
                    <li>Progress tracking and error handling</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="deliverable-card">
                <h3>✅ Clear Evaluation Outputs</h3>
                <ul>
                    <li>Comprehensive scores and leaderboards</li>
                    <li>Detailed performance reports</li>
                    <li>JSON/CSV/HTML export formats</li>
                    <li>Interactive visualizations</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="deliverable-card">
                <h3>✅ Documentation</h3>
                <ul>
                    <li>Complete README with usage examples</li>
                    <li>API documentation and configuration guides</li>
                    <li>Code comments and type hints</li>
                    <li>Environment setup instructions</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        # Stretch Goals
        st.subheader("🚀 Stretch Goals")
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.markdown("""
            **✅ Explainability**
            - AI-powered score breakdowns
            - Failure point analysis
            - Improvement recommendations
            - Detailed reasoning for each dimension
            """)
            
            st.markdown("""
            **✅ LLM Judge Integration**
            - Gemini 1.5 Flash integration
            - 7-dimensional evaluation
            - Ensemble consensus approach
            - Confidence scoring
            """)
        
        with col4:
            st.markdown("""
            **✅ Visualization**
            - Interactive dashboards
            - Score comparison charts
            - Performance heatmaps
            - Real-time analytics
            """)
            
            st.markdown("""
            **✅ Multi-Domain Support**
            - Question Answering (QA)
            - Text Summarization
            - Reasoning tasks
            - Extensible architecture
            """)
        
        # Evaluation Specifics
        st.subheader("🔬 Evaluation Specifics")
        
        col5, col6 = st.columns(2)
        
        with col5:
            st.markdown("""
            **✅ Robustness**
            - Error handling and fallbacks
            - Graceful degradation
            - Input validation
            - Comprehensive logging
            """)
            
            st.markdown("""
            **✅ Scalability**
            - Parallel processing
            - Memory-efficient operations
            - Configurable resource usage
            - Progress monitoring
            """)
        
        with col6:
            st.markdown("""
            **✅ Interpretability**
            - Clear score explanations
            - Visual feedback
            - Detailed metadata
            - Transparent methodology
            """)
            
            st.markdown("""
            **✅ Creativity**
            - Novel hybrid approach
            - AI-powered insights
            - Multi-dimensional analysis
            - Advanced visualizations
            """)
        
        # Technical Architecture
        st.subheader("🏗️ Technical Architecture")
        
        st.markdown("""
        **Core Components:**
        - **Framework**: `framework.py` - Main evaluation engine
        - **Evaluators**: Rule-based, ML-based, and hybrid approaches
        - **Analysis**: Explainability and insights generation
        - **Visualization**: Interactive dashboards and charts
        - **UI**: Streamlit web application
        
        **Key Features:**
        - Modular, extensible design
        - Async/await support for LLM calls
        - Comprehensive error handling
        - Type hints and documentation
        - Environment-based configuration
        """)
        
        # Performance Metrics
        st.subheader("📊 Performance Metrics")
        
        if 'batch_result' in st.session_state:
            result = st.session_state.batch_result
            batch_info = result.get('batch_info', {})
            
            # Performance metrics with styling
            col7, col8, col9, col10 = st.columns(4)
            
            with col7:
                st.markdown("""
                <div class="performance-metric">
                    <h4>Total Responses</h4>
                    <h2>{}</h2>
                </div>
                """.format(batch_info.get('total_responses', 0)), unsafe_allow_html=True)
            
            with col8:
                success_rate = (batch_info.get('successful_evaluations', 0) / max(batch_info.get('total_responses', 1), 1) * 100)
                st.markdown("""
                <div class="performance-metric">
                    <h4>Success Rate</h4>
                    <h2>{:.1f}%</h2>
                </div>
                """.format(success_rate), unsafe_allow_html=True)
            
            with col9:
                st.markdown("""
                <div class="performance-metric">
                    <h4>Processing Time</h4>
                    <h2>{:.2f}s</h2>
                </div>
                """.format(batch_info.get('processing_time', 0)), unsafe_allow_html=True)
            
            with col10:
                throughput = batch_info.get('total_responses', 0) / max(batch_info.get('processing_time', 1), 1)
                st.markdown("""
                <div class="performance-metric">
                    <h4>Throughput</h4>
                    <h2>{:.1f} resp/s</h2>
                </div>
                """.format(throughput), unsafe_allow_html=True)
            
            # Additional performance visualizations
            if result.get('evaluation_results'):
                st.subheader("📈 Performance Analysis")
                
                # Create performance comparison chart
                evaluation_results = result['evaluation_results']
                rule_scores = [r['scores']['composite_score'] for r in evaluation_results]
                ml_scores = []
                for r in evaluation_results:
                    if 'llm_judge' in r and r['llm_judge']:
                        ml_scores.append(r['llm_judge'].get('score', 0))
                
                if ml_scores:
                    # Performance comparison
                    perf_data = {
                        'Method': ['Rule-based', 'ML Judge'],
                        'Average Score': [
                            sum(rule_scores) / len(rule_scores),
                            sum(ml_scores) / len(ml_scores)
                        ],
                        'Min Score': [min(rule_scores), min(ml_scores)],
                        'Max Score': [max(rule_scores), max(ml_scores)]
                    }
                    
                    df_perf = pd.DataFrame(perf_data)
                    
                    col_perf1, col_perf2 = st.columns(2)
                    
                    with col_perf1:
                        fig_perf = px.bar(
                            df_perf,
                            x='Method',
                            y='Average Score',
                            title="Average Score Comparison",
                            color='Average Score',
                            color_continuous_scale='RdYlGn'
                        )
                        st.plotly_chart(fig_perf, use_container_width=True)
                    
                    with col_perf2:
                        fig_range = px.bar(
                            df_perf,
                            x='Method',
                            y=['Min Score', 'Max Score'],
                            title="Score Range Comparison",
                            color_discrete_sequence=['#ff9999', '#99ff99']
                        )
                        st.plotly_chart(fig_range, use_container_width=True)
        else:
            st.info("Run a batch evaluation to see performance metrics")

if __name__ == "__main__":
    main()
