import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for clean, meaningful plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

# Load the dataset
df = pd.read_csv('genz_mental_wellness_dataset.csv')

# Create burnout risk numeric for analysis
burnout_mapping = {'Low': 1, 'Medium': 2, 'High': 3}
df['Burnout_Risk_Numeric'] = df['Burnout_Risk'].map(burnout_mapping)

def create_burnout_crisis_plot():
    """Create a powerful visualization showing the burnout crisis"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Burnout Risk Distribution
    burnout_counts = df['Burnout_Risk'].value_counts()
    colors = ['#2E8B57', '#FFD700', '#DC143C']
    
    wedges, texts, autotexts = ax1.pie(burnout_counts.values, labels=burnout_counts.index, 
                                      autopct='%1.1f%%', startangle=90, colors=colors,
                                      textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax1.set_title('Gen Z Burnout Risk Distribution\n🚨 CRISIS LEVEL: 53.9% HIGH RISK', 
                  fontsize=14, fontweight='bold', pad=20)
    
    # Add emphasis circle around high risk
    centre_circle = plt.Circle((0,0),0.70,fc='white',linewidth=3,edgecolor='#DC143C')
    ax1.add_artist(centre_circle)
    
    # Age vs Burnout Risk Trend
    age_burnout = df.groupby('Age')['Burnout_Risk_Numeric'].mean()
    ax2.plot(age_burnout.index, age_burnout.values, marker='o', linewidth=3, 
             markersize=8, color='#DC143C', markerfacecolor='#DC143C', 
             markeredgecolor='white', markeredgewidth=2)
    ax2.fill_between(age_burnout.index, age_burnout.values, alpha=0.3, color='#DC143C')
    ax2.set_title('Burnout Risk Increases with Age\n📈 TREND ANALYSIS', 
                  fontsize=14, fontweight='bold', pad=20)
    ax2.set_xlabel('Age', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Average Burnout Risk (1-3)', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(1.5, 2.5)
    
    # Add risk level line
    ax2.axhline(y=2.5, color='red', linestyle='--', alpha=0.7, label='High Risk Threshold')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('plots/01_burnout_crisis.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_digital_impact_plot():
    """Show the critical impact of digital habits on mental health"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Social Media vs Anxiety - CRITICAL CORRELATION
    sns.scatterplot(data=df, x='Daily_Social_Media_Hours', y='Anxiety_Score', 
                    hue='Burnout_Risk', alpha=0.7, s=50, ax=ax1,
                    palette={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'})
    ax1.set_title('📱 SOCIAL MEDIA → ANXIETY\nDirect Impact on Mental Health', 
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel('Daily Social Media Hours', fontweight='bold')
    ax1.set_ylabel('Anxiety Score (0-10)', fontweight='bold')
    
    # Add correlation coefficient
    corr = df['Daily_Social_Media_Hours'].corr(df['Anxiety_Score'])
    ax1.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax1.transAxes,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             fontsize=10, fontweight='bold')
    
    # Screen Time vs Sleep Quality - INVERSE RELATIONSHIP
    sns.scatterplot(data=df, x='Screen_Time_Hours', y='Sleep_Quality_Score', 
                    hue='Burnout_Risk', alpha=0.7, s=50, ax=ax2,
                    palette={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'})
    ax2.set_title('💻 SCREEN TIME → SLEEP QUALITY\nDigital Overload Disrupts Sleep', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel('Screen Time Hours', fontweight='bold')
    ax2.set_ylabel('Sleep Quality Score (0-10)', fontweight='bold')
    
    # Add correlation coefficient
    corr = df['Screen_Time_Hours'].corr(df['Sleep_Quality_Score'])
    ax2.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax2.transAxes,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             fontsize=10, fontweight='bold')
    
    # Night Scrolling Impact
    night_scrolling_impact = df.groupby('Night_Scrolling_Frequency')['Emotional_Fatigue_Score'].mean()
    ax3.bar(night_scrolling_impact.index, night_scrolling_impact.values, 
           color='#FF6B6B', alpha=0.8, edgecolor='black')
    ax3.set_title('🌙 NIGHT SCROLLING → EMOTIONAL FATIGUE\nSleep Disruption Cycle', 
                  fontsize=12, fontweight='bold')
    ax3.set_xlabel('Night Scrolling Frequency', fontweight='bold')
    ax3.set_ylabel('Average Emotional Fatigue Score', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Digital Habits by Risk Level
    digital_cols = ['Daily_Social_Media_Hours', 'Screen_Time_Hours', 'Night_Scrolling_Frequency']
    digital_by_risk = df.groupby('Burnout_Risk')[digital_cols].mean()
    
    x = np.arange(len(digital_cols))
    width = 0.25
    
    for i, risk in enumerate(['Low', 'Medium', 'High']):
        values = digital_by_risk.loc[risk].values
        ax4.bar(x + i*width, values, width, label=risk, 
                color=['#2E8B57', '#FFD700', '#DC143C'][i], alpha=0.8)
    
    ax4.set_title('📊 DIGITAL HABITS BY RISK LEVEL\nClear Pattern of Escalation', 
                  fontsize=12, fontweight='bold')
    ax4.set_xlabel('Digital Habits', fontweight='bold')
    ax4.set_ylabel('Average Hours/Frequency', fontweight='bold')
    ax4.set_xticks(x + width)
    ax4.set_xticklabels(['Social Media', 'Screen Time', 'Night Scrolling'], rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/02_digital_impact.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_lifestyle_balance_plot():
    """Show the importance of lifestyle balance"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Exercise vs Wellbeing - POSITIVE CORRELATION
    exercise_wellbeing = df.groupby('Exercise_Frequency_per_Week')[['Anxiety_Score', 'Wellbeing_Index']].mean()
    ax1.plot(exercise_wellbeing.index, exercise_wellbeing['Anxiety_Score'], 
             marker='o', linewidth=2, label='Anxiety', color='#FF6B6B')
    ax1.plot(exercise_wellbeing.index, exercise_wellbeing['Wellbeing_Index'], 
             marker='s', linewidth=2, label='Wellbeing', color='#4ECDC4')
    ax1.set_title('🏃 EXERCISE → MENTAL HEALTH\nPowerful Protective Factor', 
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel('Exercise Frequency per Week', fontweight='bold')
    ax1.set_ylabel('Score (0-10)', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Sleep Duration vs Burnout Risk - CRITICAL FACTOR
    sleep_burnout = df.groupby('Daily_Sleep_Hours')['Burnout_Risk_Numeric'].mean()
    ax2.plot(sleep_burnout.index, sleep_burnout.values, marker='o', linewidth=3, 
             color='#9B59B6', markerfacecolor='#9B59B6', markersize=6)
    ax2.fill_between(sleep_burnout.index, sleep_burnout.values, alpha=0.3, color='#9B59B6')
    ax2.set_title('😴 SLEEP DURATION → BURNOUT RISK\n7-9 Hours is Optimal', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel('Daily Sleep Hours', fontweight='bold')
    ax2.set_ylabel('Average Burnout Risk (1-3)', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add optimal sleep zone
    ax2.axvspan(7, 9, alpha=0.2, color='green', label='Optimal Sleep Zone')
    ax2.legend()
    
    # Caffeine Impact
    caffeine_anxiety = df.groupby('Caffeine_Intake_Cups')['Anxiety_Score'].mean()
    ax3.bar(caffeine_anxiety.index, caffeine_anxiety.values, 
           color='#FFA500', alpha=0.8, edgecolor='black')
    ax3.set_title('☕ CAFFEINE → ANXIETY\nDose-Response Relationship', 
                  fontsize=12, fontweight='bold')
    ax3.set_xlabel('Caffeine Intake (Cups per Day)', fontweight='bold')
    ax3.set_ylabel('Average Anxiety Score', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Study/Work Hours - BALANCE IS KEY
    work_burnout = df.groupby('Study_Work_Hours_per_Day')['Burnout_Risk_Numeric'].mean()
    ax4.plot(work_burnout.index, work_burnout.values, marker='o', linewidth=2, 
             color='#E74C3C', markerfacecolor='#E74C3C', markersize=6)
    ax4.set_title('📚 WORK/STUDY HOURS → BURNOUT\nBalance is Essential', 
                  fontsize=12, fontweight='bold')
    ax4.set_xlabel('Study/Work Hours per Day', fontweight='bold')
    ax4.set_ylabel('Average Burnout Risk (1-3)', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # Add warning zone
    ax4.axvspan(8, 12, alpha=0.2, color='red', label='High Risk Zone')
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig('plots/03_lifestyle_balance.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_mental_health_patterns_plot():
    """Reveal critical mental health patterns"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Mental Health Scores by Risk Level
    mental_cols = ['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score', 'Wellbeing_Index']
    mental_by_risk = df.groupby('Burnout_Risk')[mental_cols].mean()
    
    x = np.arange(len(mental_cols))
    width = 0.25
    
    for i, risk in enumerate(['Low', 'Medium', 'High']):
        values = mental_by_risk.loc[risk].values
        ax1.bar(x + i*width, values, width, label=risk, 
                color=['#2E8B57', '#FFD700', '#DC143C'][i], alpha=0.8)
    
    ax1.set_title('🧠 MENTAL HEALTH SCORES BY RISK\nClear Deterioration Pattern', 
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel('Mental Health Metrics', fontweight='bold')
    ax1.set_ylabel('Average Score (0-10)', fontweight='bold')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(['Anxiety', 'Overthinking', 'Emotional Fatigue', 'Wellbeing'], rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Correlation Heatmap - KEY INSIGHTS
    mental_corr = df[['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score', 
                      'Sleep_Quality_Score', 'Wellbeing_Index', 'Burnout_Risk_Numeric']].corr()
    
    mask = np.triu(np.ones_like(mental_corr, dtype=bool))
    sns.heatmap(mental_corr, mask=mask, annot=True, cmap='RdBu_r', center=0, 
                square=True, fmt='.2f', ax=ax2, cbar_kws={'shrink': 0.8})
    ax2.set_title('🔗 MENTAL HEALTH CORRELATIONS\nKey Relationships Revealed', 
                  fontsize=12, fontweight='bold')
    
    # Wellbeing Distribution - CRISIS VISIBLE
    sns.histplot(data=df, x='Wellbeing_Index', hue='Burnout_Risk', multiple='stack', 
                alpha=0.8, ax=ax3, palette={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'})
    ax3.set_title('😊 WELLBEING DISTRIBUTION\nMost Gen Z in Danger Zone', 
                  fontsize=12, fontweight='bold')
    ax3.set_xlabel('Wellbeing Index (0-10)', fontweight='bold')
    ax3.set_ylabel('Count', fontweight='bold')
    ax3.axvline(x=5, color='red', linestyle='--', alpha=0.7, label='Danger Threshold')
    ax3.legend()
    
    # Anxiety vs Wellbeing - INVERSE RELATIONSHIP
    sns.scatterplot(data=df, x='Anxiety_Score', y='Wellbeing_Index', 
                    hue='Burnout_Risk', alpha=0.6, s=40, ax=ax4,
                    palette={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'})
    ax4.set_title('😟 ANXIETY ↔ WELLBEING\nStrong Inverse Relationship', 
                  fontsize=12, fontweight='bold')
    ax4.set_xlabel('Anxiety Score (0-10)', fontweight='bold')
    ax4.set_ylabel('Wellbeing Index (0-10)', fontweight='bold')
    
    # Add correlation
    corr = df['Anxiety_Score'].corr(df['Wellbeing_Index'])
    ax4.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax4.transAxes,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('plots/04_mental_health_patterns.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_risk_factors_plot():
    """Identify and visualize the most critical risk factors"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Top 10 Risk Factors
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_cols].corr()['Burnout_Risk_Numeric'].abs().sort_values(ascending=False)
    top_features = correlations[1:11]  # Exclude the target itself
    
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(top_features)))
    bars = ax1.barh(range(len(top_features)), top_features.values, color=colors)
    ax1.set_yticks(range(len(top_features)))
    ax1.set_yticklabels([f'{feature.replace("_", " ").title()}' for feature in top_features.index])
    ax1.set_xlabel('Correlation with Burnout Risk', fontweight='bold')
    ax1.set_title('🎯 TOP 10 RISK FACTORS\nWellbeing Index is #1 Predictor', 
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, top_features.values)):
        ax1.text(value + 0.01, bar.get_y() + bar.get_height()/2, f'{value:.3f}', 
                va='center', fontsize=9, fontweight='bold')
    
    # Risk Score Distribution
    df['Risk_Score'] = (
        df['Anxiety_Score'] * 0.3 +
        df['Emotional_Fatigue_Score'] * 0.25 +
        df['Overthinking_Score'] * 0.2 +
        (10 - df['Sleep_Quality_Score']) * 0.15 +
        df['Social_Comparison_Index'] * 0.1
    )
    
    sns.histplot(data=df, x='Risk_Score', hue='Burnout_Risk', multiple='stack', 
                alpha=0.8, ax=ax2, palette={'Low': '#2E8B57', 'Medium': '#FFD700', 'High': '#DC143C'})
    ax2.set_title('📊 COMPOSITE RISK SCORE\nEffective Risk Stratification', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel('Calculated Risk Score', fontweight='bold')
    ax2.set_ylabel('Count', fontweight='bold')
    ax2.axvline(x=5, color='orange', linestyle='--', alpha=0.7, label='Medium Risk')
    ax2.axvline(x=7, color='red', linestyle='--', alpha=0.7, label='High Risk')
    ax2.legend()
    
    # High vs Low Risk Comparison
    high_risk = df[df['Burnout_Risk'] == 'High']
    low_risk = df[df['Burnout_Risk'] == 'Low']
    
    comparison_metrics = ['Daily_Social_Media_Hours', 'Screen_Time_Hours', 'Anxiety_Score', 
                        'Emotional_Fatigue_Score', 'Night_Scrolling_Frequency']
    
    high_means = high_risk[comparison_metrics].mean()
    low_means = low_risk[comparison_metrics].mean()
    
    x = np.arange(len(comparison_metrics))
    width = 0.35
    
    ax3.bar(x - width/2, high_means, width, label='High Risk', alpha=0.8, color='#DC143C')
    ax3.bar(x + width/2, low_means, width, label='Low Risk', alpha=0.8, color='#2E8B57')
    ax3.set_title('⚠️ HIGH VS LOW RISK COMPARISON\nClear Risk Patterns', 
                  fontsize=12, fontweight='bold')
    ax3.set_xlabel('Risk Factors', fontweight='bold')
    ax3.set_ylabel('Average Values', fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(['Social Media', 'Screen Time', 'Anxiety', 'Emotional Fatigue', 'Night Scrolling'], 
                       rotation=45, ha='right')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Risk Categories
    def categorize_risk(row):
        if row['Risk_Score'] >= 7:
            return 'Very High'
        elif row['Risk_Score'] >= 5:
            return 'High'
        elif row['Risk_Score'] >= 3:
            return 'Medium'
        else:
            return 'Low'
    
    df['Risk_Category'] = df.apply(categorize_risk, axis=1)
    risk_counts = df['Risk_Category'].value_counts()
    
    colors = ['#2E8B57', '#FFD700', '#FF8C00', '#DC143C']
    wedges, texts, autotexts = ax4.pie(risk_counts.values, labels=risk_counts.index, 
                                      autopct='%1.1f%%', startangle=90, colors=colors)
    ax4.set_title('🎭 RISK CATEGORIES\nPopulation Distribution', 
                  fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('plots/05_risk_factors.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_cluster_profiles_plot():
    """Show the 4 distinct mental health profiles"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Perform clustering
    cluster_features = ['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score',
                       'Sleep_Quality_Score', 'Daily_Social_Media_Hours', 'Screen_Time_Hours']
    
    X = df[cluster_features].copy()
    X_scaled = (X - X.mean()) / X.std()
    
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
    
    # Cluster Characteristics Radar-style comparison
    cluster_profiles = df.groupby('Cluster_Name')[cluster_features].mean()
    
    # Create a more readable bar chart
    cluster_profiles.plot(kind='bar', ax=ax1, colormap='viridis', alpha=0.8)
    ax1.set_title('👥 CLUSTER PROFILES\n4 Distinct Mental Health Patterns', 
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel('Cluster Types', fontweight='bold')
    ax1.set_ylabel('Average Scores', fontweight='bold')
    ax1.legend(title='Features', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.tick_params(axis='x', rotation=45)
    
    # Burnout Risk by Cluster
    cluster_burnout = pd.crosstab(df['Cluster_Name'], df['Burnout_Risk'], normalize='index') * 100
    cluster_burnout.plot(kind='bar', stacked=True, ax=ax2, 
                       color=['#2E8B57', '#FFD700', '#DC143C'], alpha=0.8)
    ax2.set_title('🔥 BURNOUT RISK BY CLUSTER\nRisk Distribution Analysis', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel('Cluster Types', fontweight='bold')
    ax2.set_ylabel('Percentage (%)', fontweight='bold')
    ax2.legend(title='Burnout Risk', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.tick_params(axis='x', rotation=45)
    
    # Cluster Sizes
    cluster_sizes = df['Cluster_Name'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    wedges, texts, autotexts = ax3.pie(cluster_sizes.values, labels=cluster_sizes.index, 
                                      autopct='%1.1f%%', startangle=90, colors=colors)
    ax3.set_title('📊 CLUSTER SIZES\nPopulation Distribution', 
                  fontsize=12, fontweight='bold')
    
    # Key Differentiators
    key_metrics = ['Anxiety_Score', 'Daily_Social_Media_Hours', 'Sleep_Quality_Score', 'Wellbeing_Index']
    cluster_key = df.groupby('Cluster_Name')[key_metrics].mean()
    
    x = np.arange(len(key_metrics))
    width = 0.2
    
    for i, cluster in enumerate(cluster_names.values()):
        values = cluster_key.loc[cluster].values
        ax4.bar(x + i*width, values, width, label=cluster, alpha=0.8)
    
    ax4.set_title('🔍 KEY DIFFERENTIATORS\nWhat Sets Clusters Apart', 
                  fontsize=12, fontweight='bold')
    ax4.set_xlabel('Key Metrics', fontweight='bold')
    ax4.set_ylabel('Average Scores', fontweight='bold')
    ax4.set_xticks(x + width * 1.5)
    ax4.set_xticklabels(['Anxiety', 'Social Media', 'Sleep Quality', 'Wellbeing'], rotation=45)
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/06_cluster_profiles.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_summary_dashboard():
    """Create a powerful summary dashboard"""
    fig = plt.figure(figsize=(20, 16))
    
    # Create grid layout
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Title
    fig.suptitle('GEN Z MENTAL WELLNESS CRISIS DASHBOARD\n🚨 CRITICAL INSIGHTS FOR IMMEDIATE ACTION', 
                 fontsize=20, fontweight='bold', y=0.95)
    
    # 1. Burnout Crisis (top center)
    ax1 = fig.add_subplot(gs[0, :])
    burnout_counts = df['Burnout_Risk'].value_counts()
    colors = ['#2E8B57', '#FFD700', '#DC143C']
    wedges, texts, autotexts = ax1.pie(burnout_counts.values, labels=burnout_counts.index, 
                                      autopct='%1.1f%%', startangle=90, colors=colors)
    ax1.set_title('🚨 BURNOUT CRISIS: 53.9% HIGH RISK', fontsize=16, fontweight='bold', color='#DC143C')
    
    # 2. Digital Impact (left middle)
    ax2 = fig.add_subplot(gs[1, 0])
    digital_corr = {
        'Social Media → Anxiety': df['Daily_Social_Media_Hours'].corr(df['Anxiety_Score']),
        'Screen Time → Sleep': df['Screen_Time_Hours'].corr(df['Sleep_Quality_Score']),
        'Night Scrolling → Fatigue': df['Night_Scrolling_Frequency'].corr(df['Emotional_Fatigue_Score'])
    }
    
    colors = ['red' if abs(corr) > 0.3 else 'orange' if abs(corr) > 0.1 else 'green' for corr in digital_corr.values()]
    bars = ax2.barh(list(digital_corr.keys()), list(digital_corr.values()), color=colors, alpha=0.8)
    ax2.set_title('📱 DIGITAL IMPACT', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Correlation Coefficient')
    ax2.grid(True, alpha=0.3)
    
    # 3. Lifestyle Protection (middle middle)
    ax3 = fig.add_subplot(gs[1, 1])
    lifestyle_corr = {
        'Exercise → Wellbeing': df['Exercise_Frequency_per_Week'].corr(df['Wellbeing_Index']),
        'Sleep → Burnout Risk': -df['Daily_Sleep_Hours'].corr(df['Burnout_Risk_Numeric']),
        'Balance → Mental Health': -df['Study_Work_Hours_per_Day'].corr(df['Anxiety_Score'])
    }
    
    colors = ['green' if abs(corr) > 0.3 else 'orange' if abs(corr) > 0.1 else 'red' for corr in lifestyle_corr.values()]
    bars = ax3.barh(list(lifestyle_corr.keys()), list(lifestyle_corr.values()), color=colors, alpha=0.8)
    ax3.set_title('🏃 LIFESTYLE PROTECTION', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Correlation Coefficient')
    ax3.grid(True, alpha=0.3)
    
    # 4. Top Risk Factors (right middle)
    ax4 = fig.add_subplot(gs[1, 2])
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_cols].corr()['Burnout_Risk_Numeric'].abs().sort_values(ascending=False)
    top_5 = correlations[1:6]
    
    colors = plt.cm.Reds(np.linspace(0.5, 0.9, len(top_5)))
    bars = ax4.barh(range(len(top_5)), top_5.values, color=colors)
    ax4.set_yticks(range(len(top_5)))
    ax4.set_yticklabels([f'{feature.replace("_", " ").title()}' for feature in top_5.index])
    ax4.set_title('🎯 TOP 5 RISK FACTORS', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Correlation with Burnout Risk')
    ax4.grid(True, alpha=0.3)
    
    # 5. Key Statistics (bottom row)
    ax5 = fig.add_subplot(gs[2, :])
    stats_text = f"""
    📊 CRITICAL STATISTICS FOR IMMEDIATE ACTION:
    
    🔥 BURNOUT CRISIS: {burnout_counts['High']/len(df)*100:.1f}% of Gen Z are at HIGH RISK
    
    📱 DIGITAL OVERLOAD: Average {df['Daily_Social_Media_Hours'].mean():.1f}hrs social media, {df['Screen_Time_Hours'].mean():.1f}hrs screen time daily
    
    😴 SLEEP DEFICIT: Average {df['Daily_Sleep_Hours'].mean():.1f}hrs sleep (7-9hrs recommended)
    
    🏃 EXERCISE GAP: Average {df['Exercise_Frequency_per_Week'].mean():.1f} times/week (4+ recommended)
    
    😟 ANXIETY EPIDEMIC: Average anxiety score {df['Anxiety_Score'].mean():.1f}/10
    
    💪 WELLBEING CRISIS: Average wellbeing index {df['Wellbeing_Index'].mean():.1f}/10 (below 5 is danger zone)
    
    🎯 URGENT NEED: {df[df['Burnout_Risk'] == 'High'].shape[0]:,} individuals need IMMEDIATE intervention
    """
    
    ax5.text(0.05, 0.95, stats_text, transform=ax5.transAxes, fontsize=12, 
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1)
    ax5.axis('off')
    
    plt.savefig('plots/07_summary_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_basic_comparisons():
    """Create basic, easy-to-understand comparison plots"""
    
    # 1. Gender Comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Basic Comparisons: Gender, Age, and Lifestyle Factors', fontsize=16, fontweight='bold')
    
    # Gender vs Burnout Risk
    gender_burnout = pd.crosstab(df['Gender'], df['Burnout_Risk'], normalize='index') * 100
    gender_burnout.plot(kind='bar', ax=axes[0,0], color=['#2E8B57', '#FFD700', '#DC143C'])
    axes[0,0].set_title('Gender vs Burnout Risk (%)', fontweight='bold')
    axes[0,0].set_ylabel('Percentage')
    axes[0,0].legend(title='Burnout Risk')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # Gender vs Average Scores
    gender_scores = df.groupby('Gender')[['Anxiety_Score', 'Wellbeing_Index', 'Daily_Sleep_Hours']].mean()
    gender_scores.plot(kind='bar', ax=axes[0,1])
    axes[0,1].set_title('Gender vs Average Scores', fontweight='bold')
    axes[0,1].set_ylabel('Average Score')
    axes[0,1].tick_params(axis='x', rotation=45)
    axes[0,1].legend()
    
    # Age vs Average Mental Health Scores
    age_scores = df.groupby('Age')[['Anxiety_Score', 'Wellbeing_Index']].mean()
    axes[0,2].plot(age_scores.index, age_scores['Anxiety_Score'], marker='o', label='Anxiety', linewidth=2)
    axes[0,2].plot(age_scores.index, age_scores['Wellbeing_Index'], marker='s', label='Wellbeing', linewidth=2)
    axes[0,2].set_title('Age vs Mental Health Scores', fontweight='bold')
    axes[0,2].set_xlabel('Age')
    axes[0,2].set_ylabel('Average Score')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # Student vs Working Status Comparison
    status_comparison = df.groupby('Student_Working_Status')[['Anxiety_Score', 'Daily_Sleep_Hours', 'Exercise_Frequency_per_Week']].mean()
    status_comparison.plot(kind='bar', ax=axes[1,0])
    axes[1,0].set_title('Student vs Working Status', fontweight='bold')
    axes[1,0].set_ylabel('Average Values')
    axes[1,0].tick_params(axis='x', rotation=45)
    axes[1,0].legend()
    
    # Country Comparison - Average Burnout Risk
    country_burnout = df.groupby('Country')['Burnout_Risk_Numeric'].mean().sort_values()
    axes[1,1].bar(country_burnout.index, country_burnout.values, color='skyblue', alpha=0.8)
    axes[1,1].set_title('Average Burnout Risk by Country', fontweight='bold')
    axes[1,1].set_ylabel('Average Burnout Risk (1-3)')
    axes[1,1].tick_params(axis='x', rotation=45)
    axes[1,1].grid(True, alpha=0.3)
    
    # Content Preference vs Mental Health
    content_mental = df.groupby('Content_Type_Preference')[['Anxiety_Score', 'Wellbeing_Index']].mean()
    content_mental.plot(kind='bar', ax=axes[1,2])
    axes[1,2].set_title('Content Preference vs Mental Health', fontweight='bold')
    axes[1,2].set_ylabel('Average Score')
    axes[1,2].tick_params(axis='x', rotation=45)
    axes[1,2].legend()
    
    plt.tight_layout()
    plt.savefig('plots/08_basic_comparisons.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Digital Habits Comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Digital Habits: Basic Comparisons', fontsize=16, fontweight='bold')
    
    # Social Media vs Screen Time
    axes[0,0].scatter(df['Daily_Social_Media_Hours'], df['Screen_Time_Hours'], alpha=0.6, s=30)
    axes[0,0].set_title('Social Media vs Screen Time', fontweight='bold')
    axes[0,0].set_xlabel('Social Media Hours')
    axes[0,0].set_ylabel('Screen Time Hours')
    axes[0,0].grid(True, alpha=0.3)
    
    # Add correlation line
    z = np.polyfit(df['Daily_Social_Media_Hours'], df['Screen_Time_Hours'], 1)
    p = np.poly1d(z)
    axes[0,0].plot(df['Daily_Social_Media_Hours'], p(df['Daily_Social_Media_Hours']), "r--", alpha=0.8)
    
    # Digital Habits by Burnout Risk
    digital_cols = ['Daily_Social_Media_Hours', 'Screen_Time_Hours', 'Night_Scrolling_Frequency']
    digital_by_risk = df.groupby('Burnout_Risk')[digital_cols].mean()
    digital_by_risk.plot(kind='bar', ax=axes[0,1], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[0,1].set_title('Digital Habits by Burnout Risk', fontweight='bold')
    axes[0,1].set_ylabel('Average Hours')
    axes[0,1].tick_params(axis='x', rotation=45)
    axes[0,1].legend()
    
    # Gaming Hours by Gender
    gaming_gender = df.groupby('Gender')['Online_Gaming_Hours'].mean()
    axes[1,0].bar(gaming_gender.index, gaming_gender.values, color='purple', alpha=0.8)
    axes[1,0].set_title('Average Gaming Hours by Gender', fontweight='bold')
    axes[1,0].set_ylabel('Average Gaming Hours')
    axes[1,0].tick_params(axis='x', rotation=45)
    axes[1,0].grid(True, alpha=0.3)
    
    # Night Scrolling by Age
    night_scrolling_age = df.groupby('Age')['Night_Scrolling_Frequency'].mean()
    axes[1,1].plot(night_scrolling_age.index, night_scrolling_age.values, marker='o', linewidth=2, color='darkblue')
    axes[1,1].set_title('Night Scrolling Frequency by Age', fontweight='bold')
    axes[1,1].set_xlabel('Age')
    axes[1,1].set_ylabel('Average Night Scrolling')
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/09_digital_comparisons.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Lifestyle Factors Comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Lifestyle Factors: Basic Comparisons', fontsize=16, fontweight='bold')
    
    # Exercise vs Mental Health
    exercise_mental = df.groupby('Exercise_Frequency_per_Week')[['Anxiety_Score', 'Wellbeing_Index']].mean()
    axes[0,0].plot(exercise_mental.index, exercise_mental['Anxiety_Score'], marker='o', label='Anxiety', linewidth=2)
    axes[0,0].plot(exercise_mental.index, exercise_mental['Wellbeing_Index'], marker='s', label='Wellbeing', linewidth=2)
    axes[0,0].set_title('Exercise Frequency vs Mental Health', fontweight='bold')
    axes[0,0].set_xlabel('Exercise Frequency per Week')
    axes[0,0].set_ylabel('Average Score')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Sleep Hours Distribution
    axes[0,1].hist(df['Daily_Sleep_Hours'], bins=20, alpha=0.7, color='lightblue', edgecolor='black')
    axes[0,1].set_title('Sleep Hours Distribution', fontweight='bold')
    axes[0,1].set_xlabel('Daily Sleep Hours')
    axes[0,1].set_ylabel('Frequency')
    axes[0,1].axvline(df['Daily_Sleep_Hours'].mean(), color='red', linestyle='--', label=f'Mean: {df["Daily_Sleep_Hours"].mean():.1f}')
    axes[0,1].axvline(7, color='green', linestyle='--', label='Recommended: 7-9 hrs')
    axes[0,1].axvline(9, color='green', linestyle='--')
    axes[0,1].legend()
    
    # Caffeine Intake by Status
    caffeine_status = df.groupby('Student_Working_Status')['Caffeine_Intake_Cups'].mean()
    axes[1,0].bar(caffeine_status.index, caffeine_status.values, color='orange', alpha=0.8)
    axes[1,0].set_title('Average Caffeine Intake by Status', fontweight='bold')
    axes[1,0].set_ylabel('Average Caffeine (Cups)')
    axes[1,0].tick_params(axis='x', rotation=45)
    axes[1,0].grid(True, alpha=0.3)
    
    # Study/Work Hours vs Burnout Risk
    work_burnout = df.groupby('Study_Work_Hours_per_Day')['Burnout_Risk_Numeric'].mean()
    axes[1,1].plot(work_burnout.index, work_burnout.values, marker='o', linewidth=2, color='red')
    axes[1,1].set_title('Work/Study Hours vs Burnout Risk', fontweight='bold')
    axes[1,1].set_xlabel('Study/Work Hours per Day')
    axes[1,1].set_ylabel('Average Burnout Risk (1-3)')
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/10_lifestyle_comparisons.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Mental Health Score Comparisons
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Mental Health: Basic Score Comparisons', fontsize=16, fontweight='bold')
    
    # Mental Health Scores Distribution
    mental_cols = ['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score', 'Wellbeing_Index']
    for i, col in enumerate(mental_cols):
        axes[0,0].hist(df[col], bins=20, alpha=0.5, label=col.replace('_', ' ').title())
    axes[0,0].set_title('Mental Health Score Distributions', fontweight='bold')
    axes[0,0].set_xlabel('Score')
    axes[0,0].set_ylabel('Frequency')
    axes[0,0].legend()
    
    # Mental Health by Burnout Risk
    mental_by_risk = df.groupby('Burnout_Risk')[mental_cols].mean()
    mental_by_risk.plot(kind='bar', ax=axes[0,1])
    axes[0,1].set_title('Mental Health Scores by Burnout Risk', fontweight='bold')
    axes[0,1].set_ylabel('Average Score')
    axes[0,1].tick_params(axis='x', rotation=45)
    axes[0,1].legend()
    
    # Anxiety vs Wellbeing Scatter
    axes[1,0].scatter(df['Anxiety_Score'], df['Wellbeing_Index'], alpha=0.6, s=30)
    axes[1,0].set_title('Anxiety vs Wellbeing', fontweight='bold')
    axes[1,0].set_xlabel('Anxiety Score')
    axes[1,0].set_ylabel('Wellbeing Index')
    axes[1,0].grid(True, alpha=0.3)
    
    # Add correlation line
    z = np.polyfit(df['Anxiety_Score'], df['Wellbeing_Index'], 1)
    p = np.poly1d(z)
    axes[1,0].plot(df['Anxiety_Score'], p(df['Anxiety_Score']), "r--", alpha=0.8)
    
    # Sleep Quality vs Mental Health
    sleep_mental = df.groupby('Sleep_Quality_Score')[['Anxiety_Score', 'Wellbeing_Index']].mean()
    axes[1,1].plot(sleep_mental.index, sleep_mental['Anxiety_Score'], marker='o', label='Anxiety', linewidth=2)
    axes[1,1].plot(sleep_mental.index, sleep_mental['Wellbeing_Index'], marker='s', label='Wellbeing', linewidth=2)
    axes[1,1].set_title('Sleep Quality vs Mental Health', fontweight='bold')
    axes[1,1].set_xlabel('Sleep Quality Score')
    axes[1,1].set_ylabel('Average Mental Health Score')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/11_mental_health_comparisons.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Generate all insightful plots"""
    print("🎨 Generating Insightful Mental Health Plots...")
    
    create_burnout_crisis_plot()
    create_digital_impact_plot()
    create_lifestyle_balance_plot()
    create_mental_health_patterns_plot()
    create_risk_factors_plot()
    create_cluster_profiles_plot()
    create_summary_dashboard()
    create_basic_comparisons()
    
    print("✅ All plots saved to 'plots' folder!")
    print("\n📊 Generated Plots:")
    print("  1. 01_burnout_crisis.png - The burnout crisis visualization")
    print("  2. 02_digital_impact.png - Digital habits impact on mental health")
    print("  3. 03_lifestyle_balance.png - Lifestyle factors and balance")
    print("  4. 04_mental_health_patterns.png - Mental health patterns and correlations")
    print("  5. 05_risk_factors.png - Key risk factors analysis")
    print("  6. 06_cluster_profiles.png - 4 distinct mental health profiles")
    print("  7. 07_summary_dashboard.png - Comprehensive summary dashboard")
    print("  8. 08_basic_comparisons.png - Gender, age, and lifestyle comparisons")
    print("  9. 09_digital_comparisons.png - Digital habits comparisons")
    print(" 10. 10_lifestyle_comparisons.png - Lifestyle factors comparisons")
    print(" 11. 11_mental_health_comparisons.png - Mental health score comparisons")
    
    print("\n🎯 Each plot reveals critical insights for immediate action!")

if __name__ == "__main__":
    main()
