"""
People Intelligence Agent - Streamlit Demo
==========================================
Interactive dashboard showcasing ML-powered attrition prediction 
and RAG-based employee feedback analysis.

Run: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime

# Page config
st.set_page_config(
    page_title="People Intelligence Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6C757D;
        margin-top: 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .risk-high { background-color: #FFEBEE; border-left: 4px solid #E53935; padding: 1rem; border-radius: 4px; }
    .risk-medium { background-color: #FFF8E1; border-left: 4px solid #FFB300; padding: 1rem; border-radius: 4px; }
    .risk-low { background-color: #E8F5E9; border-left: 4px solid #43A047; padding: 1rem; border-radius: 4px; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# DATA LOADING (Simulated - in production, load from Delta tables)
# =============================================================================

@st.cache_data
def load_demo_data():
    """Load demo data - in production, connect to Databricks/Delta Lake"""
    
    # Simulated department summary
    dept_summary = pd.DataFrame({
        'department_name': ['Engineering', 'Sales', 'Marketing', 'Product', 'Customer Success', 'Finance', 'HR', 'Operations'],
        'total_headcount': [450, 269, 180, 120, 150, 85, 65, 151],
        'active_headcount': [402, 218, 156, 108, 122, 78, 58, 128],
        'attrition_rate': [10.7, 19.0, 13.3, 10.0, 18.7, 8.2, 10.8, 15.2],
        'avg_engagement': [3.45, 2.98, 3.22, 3.51, 3.05, 3.38, 3.42, 3.15],
        'avg_manager_score': [3.52, 2.84, 3.18, 3.48, 2.95, 3.42, 3.55, 3.08],
        'avg_growth_score': [3.28, 2.04, 2.85, 3.35, 2.45, 2.92, 3.12, 2.68],
        'enps': [25, -52, -12, 32, -28, 18, 22, -5],
        'at_risk_pct': [18.5, 61.4, 35.2, 15.8, 52.3, 22.1, 19.5, 42.8],
        'avg_salary': [142500, 104785, 98500, 138000, 72500, 125000, 95000, 68500]
    })
    
    # Simulated employee risk data
    np.random.seed(42)
    n_employees = 200
    
    employees = pd.DataFrame({
        'employee_id': [f'EMP{str(i).zfill(5)}' for i in range(1, n_employees + 1)],
        'department': np.random.choice(['Engineering', 'Sales', 'Marketing', 'Product', 'Customer Success'], n_employees, p=[0.3, 0.25, 0.15, 0.15, 0.15]),
        'tenure_years': np.random.exponential(2.5, n_employees).clip(0.1, 10),
        'engagement_score': np.random.choice([1, 2, 3, 4, 5], n_employees, p=[0.05, 0.15, 0.35, 0.30, 0.15]),
        'manager_score': np.random.choice([1, 2, 3, 4, 5], n_employees, p=[0.05, 0.12, 0.38, 0.32, 0.13]),
        'growth_score': np.random.choice([1, 2, 3, 4, 5], n_employees, p=[0.08, 0.18, 0.34, 0.28, 0.12]),
        'salary': np.random.normal(95000, 25000, n_employees).clip(55000, 180000),
        'salary_band_position': np.random.uniform(0.2, 1.0, n_employees)
    })
    
    # Calculate risk score
    employees['risk_score'] = (
        (5 - employees['engagement_score']) * 0.35 +
        (5 - employees['manager_score']) * 0.25 +
        (5 - employees['growth_score']) * 0.20 +
        (1 - employees['salary_band_position']) * 0.20
    ) / 4 * 100
    
    employees['risk_score'] = employees['risk_score'].clip(5, 95)
    employees['risk_category'] = pd.cut(employees['risk_score'], bins=[0, 30, 60, 100], labels=['Low', 'Medium', 'High'])
    
    # Exit reasons
    exit_reasons = pd.DataFrame({
        'reason': ['Compensation', 'Career Growth', 'Management', 'Work-Life Balance', 'Culture', 'Better Opportunity'],
        'count': [45, 38, 32, 28, 22, 35],
        'pct': [22.5, 19.0, 16.0, 14.0, 11.0, 17.5]
    })
    
    # Sample feedback for RAG demo
    sample_feedback = [
        {"text": "Limited career progression opportunities in my current role. I've been doing the same work for 2 years.", "sentiment": "Negative", "theme": "Growth", "dept": "Sales"},
        {"text": "My manager is incredibly supportive and helps me grow professionally.", "sentiment": "Positive", "theme": "Manager", "dept": "Engineering"},
        {"text": "Compensation feels below market for my experience level and contributions.", "sentiment": "Negative", "theme": "Compensation", "dept": "Marketing"},
        {"text": "Great team culture and collaboration. I feel supported by my colleagues.", "sentiment": "Positive", "theme": "Culture", "dept": "Product"},
        {"text": "Work-life balance has deteriorated. Too many late nights and weekend work.", "sentiment": "Negative", "theme": "Work-Life Balance", "dept": "Customer Success"},
        {"text": "The company mission really resonates with me. Proud to work here.", "sentiment": "Positive", "theme": "Culture", "dept": "Engineering"},
        {"text": "Decision-making is too slow and bureaucratic. We need to move faster.", "sentiment": "Negative", "theme": "Process", "dept": "Sales"},
        {"text": "Excellent learning and development programs. I've grown so much here.", "sentiment": "Positive", "theme": "Growth", "dept": "Product"},
    ]
    
    # SHAP feature importance
    feature_importance = pd.DataFrame({
        'feature': ['Tenure Days', 'Survey Response Count', 'Tenure Years', 'Manager Team Attrition', 
                   'Salary', 'Historical Engagement', 'Department', 'Growth Score', 'Manager Score', 'At-Risk Flag'],
        'importance': [2.32, 1.04, 0.78, 0.47, 0.35, 0.29, 0.18, 0.23, 0.17, 0.10]
    }).sort_values('importance', ascending=True)
    
    return dept_summary, employees, exit_reasons, sample_feedback, feature_importance


dept_summary, employees, exit_reasons, sample_feedback, feature_importance = load_demo_data()

# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/brain.png", width=60)
    st.markdown("## People Intelligence Agent")
    st.markdown("*AI-Powered HR Analytics*")
    
    st.divider()
    
    # Navigation
    page = st.radio(
        "Navigate",
        ["🏠 Executive Dashboard", "🎯 Attrition Model", "💬 AI Chat Agent", "📊 Department Deep Dive"],
        label_visibility="collapsed"
    )
    
    st.divider()
    
    # Quick stats
    st.markdown("### Quick Stats")
    st.metric("Total Employees", "1,470")
    st.metric("Avg Engagement", "3.24 / 5.0")
    st.metric("At-Risk Employees", "237", delta="-12 vs last month", delta_color="inverse")
    
    st.divider()
    
    st.markdown("### About")
    st.markdown("""
    This demo showcases:
    - 🔮 XGBoost attrition prediction
    - 📊 SHAP explainability
    - 🔍 RAG-powered feedback search
    - 📈 Real-time analytics
    
    Built for **DoorDash People Data Science** role.
    """)
    
    st.markdown("---")
    st.markdown("*Built by Ashwath Subramanyan*")

# =============================================================================
# PAGE: EXECUTIVE DASHBOARD
# =============================================================================

if page == "🏠 Executive Dashboard":
    st.markdown('<p class="main-header">People Intelligence Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Real-time workforce analytics powered by ML</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Top metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Overall Attrition Rate",
            value="16.1%",
            delta="-2.3% vs industry",
            delta_color="inverse"
        )
    
    with col2:
        st.metric(
            label="Employee eNPS",
            value="+12",
            delta="+8 vs Q3"
        )
    
    with col3:
        st.metric(
            label="High-Risk Employees",
            value="237",
            delta="14.2% of workforce",
            delta_color="off"
        )
    
    with col4:
        st.metric(
            label="Model Accuracy (AUC)",
            value="0.87",
            delta="Production model"
        )
    
    st.markdown("---")
    
    # Charts row
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Attrition Risk by Department")
        
        fig = px.bar(
            dept_summary.sort_values('attrition_rate', ascending=True),
            x='attrition_rate',
            y='department_name',
            orientation='h',
            color='attrition_rate',
            color_continuous_scale=['#43A047', '#FFB300', '#E53935'],
            labels={'attrition_rate': 'Attrition Rate (%)', 'department_name': ''}
        )
        fig.update_layout(
            height=400,
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=0, r=20, t=20, b=0)
        )
        fig.add_vline(x=15, line_dash="dash", line_color="gray", annotation_text="Target: 15%")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Engagement vs At-Risk %")
        
        fig = px.scatter(
            dept_summary,
            x='avg_engagement',
            y='at_risk_pct',
            size='total_headcount',
            color='department_name',
            hover_data=['enps', 'attrition_rate'],
            labels={
                'avg_engagement': 'Avg Engagement Score',
                'at_risk_pct': 'At-Risk Employees (%)',
                'department_name': 'Department'
            }
        )
        fig.update_layout(
            height=400,
            margin=dict(l=0, r=20, t=20, b=0)
        )
        # Add quadrant lines
        fig.add_hline(y=35, line_dash="dash", line_color="lightgray")
        fig.add_vline(x=3.2, line_dash="dash", line_color="lightgray")
        st.plotly_chart(fig, use_container_width=True)
    
    # Second row
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Exit Reasons (Last 12 Months)")
        
        fig = px.pie(
            exit_reasons,
            values='count',
            names='reason',
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(
            height=350,
            margin=dict(l=0, r=0, t=20, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Top Attrition Drivers (SHAP)")
        
        fig = px.bar(
            feature_importance,
            x='importance',
            y='feature',
            orientation='h',
            color='importance',
            color_continuous_scale='Blues'
        )
        fig.update_layout(
            height=350,
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=0, r=20, t=20, b=0),
            xaxis_title="Mean |SHAP| Value",
            yaxis_title=""
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: ATTRITION MODEL
# =============================================================================

elif page == "🎯 Attrition Model":
    st.markdown('<p class="main-header">Attrition Prediction Model</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">XGBoost classifier with SHAP explainability</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Model performance metrics
    st.markdown("### Model Performance")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("AUC-ROC", "0.87")
    col2.metric("Recall", "78%")
    col3.metric("Precision", "72%")
    col4.metric("F1 Score", "0.75")
    col5.metric("CV Score", "0.85 ± 0.03")
    
    st.markdown("---")
    
    # Two columns
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.markdown("### Risk Score Distribution")
        
        fig = px.histogram(
            employees,
            x='risk_score',
            nbins=30,
            color_discrete_sequence=['#667eea'],
            labels={'risk_score': 'Predicted Risk Score (%)'}
        )
        fig.add_vline(x=30, line_dash="dash", line_color="green", annotation_text="Low Risk Threshold")
        fig.add_vline(x=60, line_dash="dash", line_color="red", annotation_text="High Risk Threshold")
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Risk Categories")
        
        risk_counts = employees['risk_category'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=risk_counts.index,
            values=risk_counts.values,
            hole=.5,
            marker_colors=['#43A047', '#FFB300', '#E53935']
        )])
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # High risk employees table
    st.markdown("### High-Risk Employees (Top 10)")
    
    high_risk = employees.nlargest(10, 'risk_score')[
        ['employee_id', 'department', 'tenure_years', 'engagement_score', 
         'manager_score', 'growth_score', 'risk_score', 'risk_category']
    ].copy()
    
    high_risk['tenure_years'] = high_risk['tenure_years'].round(1)
    high_risk['risk_score'] = high_risk['risk_score'].round(0).astype(int).astype(str) + '%'
    high_risk.columns = ['Employee ID', 'Department', 'Tenure (Yrs)', 'Engagement', 
                         'Manager', 'Growth', 'Risk Score', 'Risk Level']
    
    st.dataframe(
        high_risk,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Risk Level": st.column_config.Column(width="small"),
            "Risk Score": st.column_config.Column(width="small"),
        }
    )
    
    st.markdown("---")
    
    # Individual employee lookup
    st.markdown("### Individual Risk Explanation")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        selected_emp = st.selectbox(
            "Select Employee",
            employees['employee_id'].tolist()[:20],
            index=0
        )
        
        emp_data = employees[employees['employee_id'] == selected_emp].iloc[0]
        
        st.markdown(f"""
        **Department:** {emp_data['department']}  
        **Tenure:** {emp_data['tenure_years']:.1f} years  
        **Risk Score:** {emp_data['risk_score']:.0f}%  
        **Risk Level:** {emp_data['risk_category']}
        """)
        
        if emp_data['risk_category'] == 'High':
            st.markdown('<div class="risk-high">⚠️ <strong>Action Required:</strong> Schedule stay interview within 2 weeks</div>', unsafe_allow_html=True)
        elif emp_data['risk_category'] == 'Medium':
            st.markdown('<div class="risk-medium">👀 <strong>Monitor:</strong> Review in next 1:1</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="risk-low">✓ <strong>Stable:</strong> Continue regular check-ins</div>', unsafe_allow_html=True)
    
    with col2:
        # Simulated SHAP waterfall
        factors = pd.DataFrame({
            'Factor': ['Engagement Score', 'Manager Score', 'Growth Score', 'Salary Position', 'Tenure'],
            'Impact': [
                (3 - emp_data['engagement_score']) * 8,
                (3 - emp_data['manager_score']) * 6,
                (3 - emp_data['growth_score']) * 5,
                (0.5 - emp_data['salary_band_position']) * 10,
                (2 - emp_data['tenure_years']) * 2 if emp_data['tenure_years'] < 2 else 0
            ]
        })
        
        fig = px.bar(
            factors,
            x='Impact',
            y='Factor',
            orientation='h',
            color='Impact',
            color_continuous_scale=['#43A047', '#FFFFFF', '#E53935'],
            color_continuous_midpoint=0,
            labels={'Impact': 'Impact on Risk (SHAP)'}
        )
        fig.update_layout(
            height=250,
            showlegend=False,
            coloraxis_showscale=False,
            title="Risk Factor Breakdown"
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# PAGE: AI CHAT AGENT
# =============================================================================

elif page == "💬 AI Chat Agent":
    st.markdown('<p class="main-header">People Analytics AI Agent</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Natural language queries over employee feedback</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Architecture explanation
    with st.expander("🏗️ How It Works", expanded=False):
        st.markdown("""
        **RAG Architecture:**
        1. **Vector Store**: ChromaDB with 1,500+ embedded survey comments & exit interviews
        2. **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
        3. **Tools**: Semantic search, department analytics, risk assessment, employee lookup
        4. **Routing**: Intent detection routes queries to appropriate tool
        
        **In Production**: Would integrate Claude/GPT-4 for natural language responses.
        """)
    
    # Sample queries
    st.markdown("### Try These Queries")
    
    col1, col2 = st.columns(2)
    
    sample_queries = [
        "What are employees saying about career growth?",
        "Show me Sales department analytics",
        "Why are people leaving the company?",
        "What's our attrition risk?",
    ]
    
    with col1:
        if st.button("📈 " + sample_queries[0], use_container_width=True):
            st.session_state.query = sample_queries[0]
        if st.button("📊 " + sample_queries[1], use_container_width=True):
            st.session_state.query = sample_queries[1]
    
    with col2:
        if st.button("🚪 " + sample_queries[2], use_container_width=True):
            st.session_state.query = sample_queries[2]
        if st.button("⚠️ " + sample_queries[3], use_container_width=True):
            st.session_state.query = sample_queries[3]
    
    st.markdown("---")
    
    # Chat interface
    query = st.text_input(
        "Ask a question about your workforce:",
        value=st.session_state.get('query', ''),
        placeholder="e.g., What concerns are Engineering employees raising?"
    )
    
    if query:
        st.markdown("---")
        
        # Simulate agent response
        with st.spinner("🔍 Searching employee feedback..."):
            import time
            time.sleep(0.5)  # Simulate processing
        
        # Detect intent and respond
        query_lower = query.lower()
        
        if 'sales' in query_lower and ('analytics' in query_lower or 'department' in query_lower or 'show' in query_lower):
            # Department analytics response
            st.markdown("### 📊 Sales Department Analytics")
            
            sales = dept_summary[dept_summary['department_name'] == 'Sales'].iloc[0]
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Headcount", f"{int(sales['active_headcount'])}")
            col2.metric("Attrition Rate", f"{sales['attrition_rate']}%", delta="Above target", delta_color="inverse")
            col3.metric("Engagement", f"{sales['avg_engagement']:.2f}/5", delta="Below avg", delta_color="inverse")
            
            st.warning("⚠️ **Alert**: Sales has 61.4% employees flagged as at-risk. Recommend immediate skip-level conversations.")
        
        elif 'growth' in query_lower or 'career' in query_lower:
            # Feedback search response
            st.markdown("### 🔍 Employee Feedback: Career Growth")
            
            growth_feedback = [f for f in sample_feedback if f['theme'] == 'Growth']
            
            for i, fb in enumerate(growth_feedback, 1):
                sentiment_color = "🟢" if fb['sentiment'] == 'Positive' else "🔴"
                st.markdown(f"""
                **{i}. {sentiment_color} [{fb['dept']}]**  
                *"{fb['text']}"*
                """)
            
            st.info("💡 **Insight**: Growth concerns appear most frequently in Sales (32%) and Customer Success (28%). Consider career pathing workshops.")
        
        elif 'leaving' in query_lower or 'exit' in query_lower or 'why' in query_lower:
            # Exit analysis
            st.markdown("### 🚪 Exit Interview Analysis")
            
            fig = px.bar(
                exit_reasons.sort_values('count', ascending=True),
                x='count',
                y='reason',
                orientation='h',
                color='count',
                color_continuous_scale='Reds'
            )
            fig.update_layout(height=300, showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("""
            **Key Findings:**
            - **Compensation** (22.5%) - Most cited reason; consider market adjustment
            - **Career Growth** (19%) - Lack of visible progression paths
            - **Better Opportunity** (17.5%) - Competitors actively recruiting
            """)
        
        elif 'risk' in query_lower or 'attrition' in query_lower:
            # Risk assessment
            st.markdown("### ⚠️ Attrition Risk Assessment")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                **Company-Wide Risk: 🟡 MODERATE**
                
                | Metric | Value |
                |--------|-------|
                | Historical Attrition | 16.1% |
                | Currently At-Risk | 237 (16.1%) |
                | Low Engagement | 89 employees |
                
                **Top Risk Departments:**
                1. Sales (61% at-risk)
                2. Customer Success (52% at-risk)
                3. Operations (43% at-risk)
                """)
            
            with col2:
                risk_by_dept = dept_summary[['department_name', 'at_risk_pct']].sort_values('at_risk_pct', ascending=True)
                fig = px.bar(risk_by_dept, x='at_risk_pct', y='department_name', orientation='h',
                            color='at_risk_pct', color_continuous_scale=['green', 'yellow', 'red'])
                fig.update_layout(height=300, showlegend=False, coloraxis_showscale=False,
                                xaxis_title="At-Risk %", yaxis_title="")
                st.plotly_chart(fig, use_container_width=True)
        
        else:
            # Default search response
            st.markdown("### 🔍 Search Results")
            
            relevant = [f for f in sample_feedback if any(word in f['text'].lower() for word in query_lower.split())]
            if not relevant:
                relevant = sample_feedback[:3]
            
            for i, fb in enumerate(relevant[:4], 1):
                sentiment_color = "🟢" if fb['sentiment'] == 'Positive' else "🔴"
                st.markdown(f"""
                **{i}. {sentiment_color} [{fb['dept']}] - {fb['theme']}**  
                *"{fb['text']}"*
                """)

# =============================================================================
# PAGE: DEPARTMENT DEEP DIVE
# =============================================================================

elif page == "📊 Department Deep Dive":
    st.markdown('<p class="main-header">Department Analytics</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Detailed workforce metrics by department</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Department selector
    selected_dept = st.selectbox(
        "Select Department",
        dept_summary['department_name'].tolist()
    )
    
    dept_data = dept_summary[dept_summary['department_name'] == selected_dept].iloc[0]
    
    st.markdown("---")
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Headcount", f"{int(dept_data['active_headcount'])}")
    col2.metric("Attrition", f"{dept_data['attrition_rate']}%", 
                delta=f"{dept_data['attrition_rate'] - 15:.1f}% vs target",
                delta_color="inverse" if dept_data['attrition_rate'] > 15 else "normal")
    col3.metric("Engagement", f"{dept_data['avg_engagement']:.2f}/5.0")
    col4.metric("eNPS", f"{int(dept_data['enps'])}")
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Engagement Breakdown")
        
        engagement_data = pd.DataFrame({
            'Metric': ['Engagement', 'Manager', 'Growth'],
            'Score': [dept_data['avg_engagement'], dept_data['avg_manager_score'], dept_data['avg_growth_score']],
            'Benchmark': [3.3, 3.3, 3.0]
        })
        
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Score', x=engagement_data['Metric'], y=engagement_data['Score'], marker_color='#667eea'))
        fig.add_trace(go.Bar(name='Benchmark', x=engagement_data['Metric'], y=engagement_data['Benchmark'], marker_color='lightgray'))
        fig.update_layout(barmode='group', height=300, legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Risk Distribution")
        
        dept_employees = employees[employees['department'] == selected_dept] if selected_dept in employees['department'].values else employees.sample(30)
        
        fig = px.histogram(dept_employees, x='risk_score', nbins=15, color_discrete_sequence=['#667eea'])
        fig.update_layout(height=300, xaxis_title="Risk Score (%)", yaxis_title="Employees")
        st.plotly_chart(fig, use_container_width=True)
    
    # Recommendations
    st.markdown("### 💡 Recommendations")
    
    if dept_data['attrition_rate'] > 18:
        st.error("🔴 **High Attrition Alert**: Conduct stay interviews with top performers immediately.")
    
    if dept_data['avg_engagement'] < 3.2:
        st.warning("🟡 **Engagement Below Target**: Review manager effectiveness and workload distribution.")
    
    if dept_data['avg_growth_score'] < 2.8:
        st.warning("🟡 **Growth Concerns**: Create visible career paths and increase L&D investment.")
    
    if dept_data['enps'] < 0:
        st.error("🔴 **Negative eNPS**: Deep-dive into detractor feedback; consider focus groups.")
    
    if dept_data['attrition_rate'] <= 15 and dept_data['avg_engagement'] >= 3.3:
        st.success("🟢 **Healthy Department**: Continue current practices; share best practices with other teams.")

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6C757D; font-size: 0.9rem;'>
    <strong>People Intelligence Agent</strong> | Built for DoorDash People Data Science Role<br>
    Tech Stack: Python, XGBoost, SHAP, ChromaDB, LangChain, Streamlit<br>
    <a href="https://github.com/ashwath-subramanyan" target="_blank">GitHub</a> | 
    <a href="https://linkedin.com/in/ashwath-subramanyan" target="_blank">LinkedIn</a>
</div>
""", unsafe_allow_html=True)
