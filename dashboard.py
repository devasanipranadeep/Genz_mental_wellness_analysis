import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Gen Z Mental Wellness Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #ff7f0e;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .insight-box {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load and preprocess data
@st.cache_data
def load_data():
    df = pd.read_csv('genz_mental_wellness_dataset.csv')
    
    # Create burnout risk numeric for analysis
    burnout_mapping = {'Low': 1, 'Medium': 2, 'High': 3}
    df['Burnout_Risk_Numeric'] = df['Burnout_Risk'].map(burnout_mapping)
    
    # Create risk score
    df['Risk_Score'] = (
        df['Anxiety_Score'] * 0.3 +
        df['Emotional_Fatigue_Score'] * 0.25 +
        df['Overthinking_Score'] * 0.2 +
        (10 - df['Sleep_Quality_Score']) * 0.15 +
        df['Social_Comparison_Index'] * 0.1
    )
    
    # Create clusters
    cluster_features = ['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score',
                       'Sleep_Quality_Score', 'Daily_Social_Media_Hours', 'Screen_Time_Hours']
    
    X = df[cluster_features].copy()
    X_scaled = StandardScaler().fit_transform(X)
    
    kmeans = KMeans(n_clusters=4, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Cluster names
    cluster_names = {
        0: "Digital Addicts",
        1: "Balanced Achievers", 
        2: "Stressed Students",
        3: "Sleep Deprived"
    }
    df['Cluster_Name'] = df['Cluster'].map(cluster_names)
    
    return df

df = load_data()

# Header
st.markdown('<h1 class="main-header">🧠 Gen Z Mental Wellness Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #666; font-size: 1.1rem;">Comprehensive Analysis of Mental Health Patterns in Young Adults (Ages 18-26)</p>', unsafe_allow_html=True)

# Key Metrics Row
col1, col2, col3, col4 = st.columns(4)

with col1:
    high_risk_pct = (df['Burnout_Risk'] == 'High').mean() * 100
    st.markdown(f'<div class="metric-card"><h3>{high_risk_pct:.1f}%</h3><p>High Burnout Risk</p></div>', unsafe_allow_html=True)

with col2:
    avg_social = df['Daily_Social_Media_Hours'].mean()
    st.markdown(f'<div class="metric-card"><h3>{avg_social:.1f} hrs</h3><p>Daily Social Media</p></div>', unsafe_allow_html=True)

with col3:
    avg_sleep = df['Daily_Sleep_Hours'].mean()
    st.markdown(f'<div class="metric-card"><h3>{avg_sleep:.1f} hrs</h3><p>Average Sleep</p></div>', unsafe_allow_html=True)

with col4:
    avg_anxiety = df['Anxiety_Score'].mean()
    st.markdown(f'<div class="metric-card"><h3>{avg_anxiety:.1f}/10</h3><p>Anxiety Score</p></div>', unsafe_allow_html=True)

# Sidebar for filters
st.sidebar.markdown('<h2 class="sub-header">🔍 Filters</h2>', unsafe_allow_html=True)

# Country filter
selected_countries = st.sidebar.multiselect(
    'Select Countries',
    options=df['Country'].unique(),
    default=df['Country'].unique()
)

# Gender filter
selected_genders = st.sidebar.multiselect(
    'Select Gender',
    options=df['Gender'].unique(),
    default=df['Gender'].unique()
)

# Age range filter
age_range = st.sidebar.slider(
    'Age Range',
    min_value=int(df['Age'].min()),
    max_value=int(df['Age'].max()),
    value=(int(df['Age'].min()), int(df['Age'].max()))
)

# Burnout risk filter
burnout_filter = st.sidebar.selectbox(
    'Burnout Risk Filter',
    options=['All', 'Low', 'Medium', 'High'],
    index=0
)

# Apply filters
filtered_df = df[
    (df['Country'].isin(selected_countries)) &
    (df['Gender'].isin(selected_genders)) &
    (df['Age'] >= age_range[0]) &
    (df['Age'] <= age_range[1])
]

if burnout_filter != 'All':
    filtered_df = filtered_df[filtered_df['Burnout_Risk'] == burnout_filter]

# Main content tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🧠 Mental Health", "📱 Digital Habits", "🏃 Lifestyle", "🎯 Clusters"])

with tab1:
    st.markdown('<h2 class="sub-header">📊 Mental Health Overview</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Burnout Risk Distribution
        burnout_counts = filtered_df['Burnout_Risk'].value_counts()
        fig_burnout = px.pie(
            values=burnout_counts.values,
            names=burnout_counts.index,
            title='Burnout Risk Distribution',
            color_discrete_map={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'}
        )
        fig_burnout.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_burnout, use_container_width=True)
    
    with col2:
        # Age Distribution
        fig_age = px.histogram(
            filtered_df, 
            x='Age', 
            color='Burnout_Risk',
            title='Age Distribution by Burnout Risk',
            nbins=20,
            color_discrete_map={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'}
        )
        st.plotly_chart(fig_age, use_container_width=True)
    
    # Key Insights
    st.markdown('<h3 class="sub-header">💡 Key Insights</h3>', unsafe_allow_html=True)
    
    current_high_risk = (filtered_df['Burnout_Risk'] == 'High').mean() * 100
    current_social = filtered_df['Daily_Social_Media_Hours'].mean()
    current_sleep = filtered_df['Daily_Sleep_Hours'].mean()
    
    st.markdown(f'''
    <div class="insight-box" style="border-left-color: #DC143C; background-color: #ffebee;">
        <strong style="color: #DC143C;">🚨 Critical Finding:</strong> <span style="color: #DC143C;">{current_high_risk:.1f}% of the selected population shows high burnout risk.</span>
    </div>
    <div class="insight-box" style="border-left-color: #1f77b4; background-color: #e3f2fd;">
        <strong style="color: #1f77b4;">📱 Digital Impact:</strong> <span style="color: #1f77b4;">Average social media usage is {current_social:.1f} hours per day.</span>
    </div>
    <div class="insight-box" style="border-left-color: #9c27b0; background-color: #f3e5f5;">
        <strong style="color: #9c27b0;">😴 Sleep Concern:</strong> <span style="color: #9c27b0;">Average sleep duration is {current_sleep:.1f} hours per night.</span>
    </div>
    ''', unsafe_allow_html=True)

with tab2:
    st.markdown('<h2 class="sub-header">🧠 Mental Health Analysis</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Mental Health Scores
        mental_cols = ['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score', 'Wellbeing_Index']
        mental_means = filtered_df[mental_cols].mean()
        
        fig_mental = go.Figure()
        fig_mental.add_trace(go.Bar(
            x=mental_means.index,
            y=mental_means.values,
            marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        ))
        fig_mental.update_layout(
            title='Average Mental Health Scores',
            xaxis_title='Metrics',
            yaxis_title='Average Score (0-10)',
            showlegend=False
        )
        st.plotly_chart(fig_mental, use_container_width=True)
    
    with col2:
        # Anxiety vs Wellbeing Scatter
        fig_scatter = px.scatter(
            filtered_df,
            x='Anxiety_Score',
            y='Wellbeing_Index',
            color='Burnout_Risk',
            size='Risk_Score',
            title='Anxiety vs Wellbeing Index',
            color_discrete_map={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'},
            hover_data=['Age', 'Gender']
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Mental Health Correlation Heatmap
    st.markdown('<h3>Mental Health Correlations</h3>', unsafe_allow_html=True)
    
    mental_corr = filtered_df[['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score', 
                               'Sleep_Quality_Score', 'Wellbeing_Index', 'Social_Comparison_Index']].corr()
    
    fig_corr = px.imshow(
        mental_corr,
        text_auto=True,
        aspect="auto",
        title='Mental Health Metrics Correlation',
        color_continuous_scale='RdBu_r'
    )
    st.plotly_chart(fig_corr, use_container_width=True)

with tab3:
    st.markdown('<h2 class="sub-header">📱 Digital Habits Impact</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Social Media vs Anxiety
        fig_social = px.scatter(
            filtered_df,
            x='Daily_Social_Media_Hours',
            y='Anxiety_Score',
            color='Burnout_Risk',
            title='Social Media Hours vs Anxiety',
            color_discrete_map={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'}
        )
        st.plotly_chart(fig_social, use_container_width=True)
    
    with col2:
        # Screen Time Distribution
        fig_screen = px.box(
            filtered_df,
            x='Burnout_Risk',
            y='Screen_Time_Hours',
            title='Screen Time by Burnout Risk',
            color_discrete_map={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'}
        )
        st.plotly_chart(fig_screen, use_container_width=True)
    
    # Content Preferences
    st.markdown('<h3>Content Preferences Impact</h3>', unsafe_allow_html=True)
    
    content_impact = filtered_df.groupby('Content_Type_Preference')[['Anxiety_Score', 'Wellbeing_Index']].mean()
    
    fig_content = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Average Anxiety by Content Type', 'Average Wellbeing by Content Type'),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )
    
    fig_content.add_trace(
        go.Bar(x=content_impact.index, y=content_impact['Anxiety_Score'], name='Anxiety', marker_color='#FF6B6B'),
        row=1, col=1
    )
    
    fig_content.add_trace(
        go.Bar(x=content_impact.index, y=content_impact['Wellbeing_Index'], name='Wellbeing', marker_color='#96CEB4'),
        row=1, col=2
    )
    
    fig_content.update_layout(showlegend=False, title_text="Content Type Impact on Mental Health")
    st.plotly_chart(fig_content, use_container_width=True)

with tab4:
    st.markdown('<h2 class="sub-header">🏃 Lifestyle Factors</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Sleep Analysis
        fig_sleep = px.scatter(
            filtered_df,
            x='Daily_Sleep_Hours',
            y='Sleep_Quality_Score',
            color='Burnout_Risk',
            size='Wellbeing_Index',
            title='Sleep Duration vs Quality',
            color_discrete_map={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'}
        )
        st.plotly_chart(fig_sleep, use_container_width=True)
    
    with col2:
        # Exercise Impact
        exercise_impact = filtered_df.groupby('Exercise_Frequency_per_Week')['Burnout_Risk_Numeric'].mean()
        
        fig_exercise = go.Figure()
        fig_exercise.add_trace(go.Scatter(
            x=exercise_impact.index,
            y=exercise_impact.values,
            mode='markers+lines',
            marker=dict(size=10, color='#45B7D1'),
            line=dict(width=3)
        ))
        fig_exercise.update_layout(
            title='Exercise Frequency vs Burnout Risk',
            xaxis_title='Exercise Frequency per Week',
            yaxis_title='Average Burnout Risk (1-3)'
        )
        st.plotly_chart(fig_exercise, use_container_width=True)
    
    # Lifestyle Factors Comparison
    st.markdown('<h3>Lifestyle Factors Comparison</h3>', unsafe_allow_html=True)
    
    lifestyle_cols = ['Exercise_Frequency_per_Week', 'Daily_Sleep_Hours', 'Caffeine_Intake_Cups']
    lifestyle_by_risk = filtered_df.groupby('Burnout_Risk')[lifestyle_cols].mean()
    
    fig_lifestyle = go.Figure()
    
    for i, col in enumerate(lifestyle_cols):
        fig_lifestyle.add_trace(go.Bar(
            name=col.replace('_', ' ').title(),
            x=lifestyle_by_risk.index,
            y=lifestyle_by_risk[col],
            xaxis='x' if i == 0 else f'x{i+1}',
            yaxis='y' if i == 0 else f'y{i+1}'
        ))
    
    fig_lifestyle.update_layout(
        title='Lifestyle Factors by Burnout Risk',
        barmode='group'
    )
    st.plotly_chart(fig_lifestyle, use_container_width=True)

with tab5:
    st.markdown('<h2 class="sub-header">🎯 Mental Health Clusters</h2>', unsafe_allow_html=True)
    
    # Cluster distribution
    col1, col2 = st.columns(2)
    
    with col1:
        cluster_counts = filtered_df['Cluster_Name'].value_counts()
        fig_cluster_pie = px.pie(
            values=cluster_counts.values,
            names=cluster_counts.index,
            title='Mental Health Profile Distribution'
        )
        st.plotly_chart(fig_cluster_pie, use_container_width=True)
    
    with col2:
        # Burnout Risk by Cluster
        cluster_burnout = pd.crosstab(filtered_df['Cluster_Name'], filtered_df['Burnout_Risk'], normalize='index')
        
        fig_cluster_burnout = go.Figure()
        
        for risk in ['Low', 'Medium', 'High']:
            if risk in cluster_burnout.columns:
                fig_cluster_burnout.add_trace(go.Bar(
                    name=risk,
                    x=cluster_burnout.index,
                    y=cluster_burnout[risk],
                    marker_color={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'}[risk]
                ))
        
        fig_cluster_burnout.update_layout(
            title='Burnout Risk by Mental Health Profile',
            barmode='stack',
            xaxis_title='Cluster',
            yaxis_title='Proportion'
        )
        st.plotly_chart(fig_cluster_burnout, use_container_width=True)
    
    # Cluster Characteristics
    st.markdown('<h3>Cluster Characteristics</h3>', unsafe_allow_html=True)
    
    cluster_features = ['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score',
                       'Sleep_Quality_Score', 'Daily_Social_Media_Hours', 'Screen_Time_Hours']
    
    cluster_profiles = filtered_df.groupby('Cluster_Name')[cluster_features].mean()
    
    fig_cluster_heatmap = px.imshow(
        cluster_profiles,
        text_auto=True,
        aspect="auto",
        title='Cluster Characteristics Heatmap',
        color_continuous_scale='Viridis'
    )
    st.plotly_chart(fig_cluster_heatmap, use_container_width=True)
    
    # Cluster Descriptions
    st.markdown("""
    ### 📋 Cluster Descriptions
    
    **📱 Digital Addicts:** High screen time, high social media usage, moderate anxiety levels, high burnout risk
    
    **🏆 Balanced Achievers:** Moderate digital usage, regular exercise, good sleep quality, low burnout risk
    
    **📚 Stressed Students:** High study/work hours, low exercise frequency, high anxiety and overthinking
    
    **😴 Sleep Deprived:** Poor sleep quality, high night scrolling frequency, low wellbeing index
    """)

# Footer
st.markdown('---')
st.markdown('<p style="text-align: center; color: #666;">🧠 Gen Z Mental Wellness Dashboard | Analysis of 10,000 young adults across 6 countries</p>', unsafe_allow_html=True)
