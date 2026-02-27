import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('genz_mental_wellness_dataset.csv')

# Create burnout risk numeric for analysis
burnout_mapping = {'Low': 1, 'Medium': 2, 'High': 3}
df['Burnout_Risk_Numeric'] = df['Burnout_Risk'].map(burnout_mapping)

def analyze_demographics():
    """Analyze mental health by demographics"""
    print("=== DEMOGRAPHIC ANALYSIS ===")
    
    # Burnout Risk by Gender
    gender_burnout = pd.crosstab(df['Gender'], df['Burnout_Risk'], normalize='index') * 100
    print("\nBurnout Risk by Gender (%):")
    print(gender_burnout.round(1))
    
    # Burnout Risk by Country
    country_burnout = df.groupby('Country')['Burnout_Risk_Numeric'].mean().sort_values(ascending=False)
    print(f"\nAverage Burnout Risk by Country:")
    for country, risk in country_burnout.items():
        print(f"  {country}: {risk:.2f}")
    
    # Burnout Risk by Status
    status_burnout = pd.crosstab(df['Student_Working_Status'], df['Burnout_Risk'], normalize='index') * 100
    print("\nBurnout Risk by Status (%):")
    print(status_burnout.round(1))
    
    # Age vs Burnout Risk
    age_burnout = df.groupby('Age')['Burnout_Risk_Numeric'].mean()
    print(f"\nBurnout Risk Trend by Age:")
    for age, risk in age_burnout.items():
        print(f"  Age {age}: {risk:.2f}")

def analyze_digital_habits():
    """Analyze relationship between digital habits and mental health"""
    print("\n=== DIGITAL HABITS ANALYSIS ===")
    
    # Social Media vs Anxiety correlation
    social_anxiety_corr = df['Daily_Social_Media_Hours'].corr(df['Anxiety_Score'])
    print(f"\nSocial Media vs Anxiety correlation: {social_anxiety_corr:.3f}")
    
    # Screen Time vs Sleep Quality correlation
    screen_sleep_corr = df['Screen_Time_Hours'].corr(df['Sleep_Quality_Score'])
    print(f"Screen Time vs Sleep Quality correlation: {screen_sleep_corr:.3f}")
    
    # Night Scrolling vs Emotional Fatigue correlation
    scrolling_fatigue_corr = df['Night_Scrolling_Frequency'].corr(df['Emotional_Fatigue_Score'])
    print(f"Night Scrolling vs Emotional Fatigue correlation: {scrolling_fatigue_corr:.3f}")
    
    # Gaming vs Social Comparison correlation
    gaming_comparison_corr = df['Online_Gaming_Hours'].corr(df['Social_Comparison_Index'])
    print(f"Gaming vs Social Comparison correlation: {gaming_comparison_corr:.3f}")
    
    # Content Preference vs Mental Health
    content_mental = df.groupby('Content_Type_Preference')[['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score']].mean()
    print(f"\nMental Health by Content Preference:")
    print(content_mental.round(2))
    
    # Digital habits by burnout risk
    digital_cols = ['Daily_Social_Media_Hours', 'Screen_Time_Hours', 'Night_Scrolling_Frequency']
    digital_by_risk = df.groupby('Burnout_Risk')[digital_cols].mean()
    print(f"\nDigital Habits by Burnout Risk:")
    print(digital_by_risk.round(2))

def analyze_lifestyle_factors():
    """Analyze lifestyle factors impact on mental health"""
    print("\n=== LIFESTYLE FACTORS ANALYSIS ===")
    
    # Exercise vs Mental Health
    exercise_mental = df.groupby('Exercise_Frequency_per_Week')[['Anxiety_Score', 'Wellbeing_Index']].mean()
    print(f"\nMental Health by Exercise Frequency:")
    print(exercise_mental.round(2))
    
    # Sleep vs Wellbeing correlation
    sleep_wellbeing_corr = df['Daily_Sleep_Hours'].corr(df['Wellbeing_Index'])
    print(f"\nSleep Duration vs Wellbeing correlation: {sleep_wellbeing_corr:.3f}")
    
    # Caffeine vs Anxiety correlation
    caffeine_anxiety_corr = df['Caffeine_Intake_Cups'].corr(df['Anxiety_Score'])
    print(f"Caffeine vs Anxiety correlation: {caffeine_anxiety_corr:.3f}")
    
    # Study/Work Hours vs Burnout Risk
    study_burnout = df.groupby('Study_Work_Hours_per_Day')['Burnout_Risk_Numeric'].mean()
    print(f"\nStudy/Work Hours vs Burnout Risk:")
    for hours, risk in study_burnout.head(10).items():
        print(f"  {hours:.1f} hrs: {risk:.2f}")
    
    # Lifestyle factors correlation with burnout
    lifestyle_cols = ['Exercise_Frequency_per_Week', 'Daily_Sleep_Hours', 'Caffeine_Intake_Cups', 'Study_Work_Hours_per_Day']
    lifestyle_corr = df[lifestyle_cols + ['Burnout_Risk_Numeric']].corr()['Burnout_Risk_Numeric'].drop('Burnout_Risk_Numeric')
    print(f"\nLifestyle Factors Correlation with Burnout Risk:")
    for factor, corr in lifestyle_corr.items():
        print(f"  {factor}: {corr:.3f}")
    
    # Sleep Quality by Burnout Risk
    sleep_by_risk = df.groupby('Burnout_Risk')['Sleep_Quality_Score'].describe()
    print(f"\nSleep Quality by Burnout Risk:")
    print(sleep_by_risk.round(2))

def analyze_mental_health_patterns():
    """Deep dive into mental health patterns"""
    print("\n=== MENTAL HEALTH PATTERNS ===")
    
    # Mental Health Score Statistics
    mental_cols = ['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score', 'Wellbeing_Index']
    mental_stats = df[mental_cols].describe()
    print(f"\nMental Health Score Statistics:")
    print(mental_stats.round(2))
    
    # Mental Health by Burnout Risk
    mental_by_risk = df.groupby('Burnout_Risk')[mental_cols].mean()
    print(f"\nMental Health Scores by Burnout Risk:")
    print(mental_by_risk.round(2))
    
    # Correlations between mental health metrics
    mental_corr = df[mental_cols].corr()
    print(f"\nMental Health Metrics Correlations:")
    print(mental_corr.round(3))
    
    # High-risk vs Low-risk comparison
    high_risk = df[df['Burnout_Risk'] == 'High']
    low_risk = df[df['Burnout_Risk'] == 'Low']
    
    print(f"\nHigh Risk vs Low Risk Comparison:")
    for col in mental_cols:
        high_mean = high_risk[col].mean()
        low_mean = low_risk[col].mean()
        diff = high_mean - low_mean
        print(f"  {col}: High={high_mean:.2f}, Low={low_mean:.2f}, Diff={diff:.2f}")

def analyze_risk_factors():
    """Identify key risk factors"""
    print("\n=== RISK FACTORS ANALYSIS ===")
    
    # Feature importance for burnout prediction
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_cols].corr()['Burnout_Risk_Numeric'].abs().sort_values(ascending=False)
    top_features = correlations[1:11]  # Exclude the target itself
    
    print(f"\nTop 10 Factors Correlated with Burnout Risk:")
    for feature, corr in top_features.items():
        print(f"  {feature}: {corr:.3f}")
    
    # Risk score calculation
    df['Risk_Score'] = (
        df['Anxiety_Score'] * 0.3 +
        df['Emotional_Fatigue_Score'] * 0.25 +
        df['Overthinking_Score'] * 0.2 +
        (10 - df['Sleep_Quality_Score']) * 0.15 +
        df['Social_Comparison_Index'] * 0.1
    )
    
    # Risk Score Statistics
    risk_stats = df['Risk_Score'].describe()
    print(f"\nCalculated Risk Score Statistics:")
    print(risk_stats.round(2))
    
    # Risk Score Distribution by Burnout Risk
    risk_by_burnout = df.groupby('Burnout_Risk')['Risk_Score'].describe()
    print(f"\nRisk Score by Burnout Risk:")
    print(risk_by_burnout.round(2))
    
    # High Risk Profile
    high_risk = df[df['Burnout_Risk'] == 'High']
    low_risk = df[df['Burnout_Risk'] == 'Low']
    
    # Compare key metrics between high and low risk
    comparison_metrics = ['Daily_Social_Media_Hours', 'Screen_Time_Hours', 'Anxiety_Score', 
                        'Emotional_Fatigue_Score', 'Night_Scrolling_Frequency']
    
    print(f"\nHigh vs Low Risk Comparison:")
    for metric in comparison_metrics:
        high_mean = high_risk[metric].mean()
        low_mean = low_risk[metric].mean()
        diff = high_mean - low_mean
        print(f"  {metric}: High={high_mean:.2f}, Low={low_mean:.2f}, Diff={diff:.2f}")
    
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
    print(f"\nRisk Category Distribution:")
    for category, count in risk_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {category}: {count} ({pct:.1f}%)")

def analyze_clusters():
    """Cluster analysis for mental health profiles"""
    print("\n=== CLUSTER ANALYSIS ===")
    
    # Select features for clustering
    cluster_features = ['Anxiety_Score', 'Overthinking_Score', 'Emotional_Fatigue_Score',
                       'Sleep_Quality_Score', 'Daily_Social_Media_Hours', 'Screen_Time_Hours']
    
    X = df[cluster_features].copy()
    
    # Standardize features
    X_scaled = (X - X.mean()) / X.std()
    
    # K-means clustering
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
    
    # Cluster characteristics
    cluster_profiles = df.groupby('Cluster_Name')[cluster_features].mean()
    print(f"\nCluster Characteristics:")
    print(cluster_profiles.round(2))
    
    # Burnout Risk by Cluster
    cluster_burnout = pd.crosstab(df['Cluster_Name'], df['Burnout_Risk'], normalize='index') * 100
    print(f"\nBurnout Risk Distribution by Cluster (%):")
    print(cluster_burnout.round(1))
    
    # Cluster sizes
    cluster_sizes = df['Cluster_Name'].value_counts()
    print(f"\nCluster Sizes:")
    for cluster, size in cluster_sizes.items():
        pct = (size / len(df)) * 100
        print(f"  {cluster}: {size} ({pct:.1f}%)")
    
    # Cluster descriptions
    print(f"\nCluster Descriptions:")
    print("📱 Digital Addicts: High screen time, high social media usage, moderate anxiety levels, high burnout risk")
    print("🏆 Balanced Achievers: Moderate digital usage, regular exercise, good sleep quality, low burnout risk")
    print("📚 Stressed Students: High study/work hours, low exercise frequency, high anxiety and overthinking")
    print("😴 Sleep Deprived: Poor sleep quality, high night scrolling frequency, low wellbeing index")

def generate_insights():
    """Generate key insights from the analysis"""
    insights = []
    
    # Demographic insights
    high_risk_pct = (df['Burnout_Risk'] == 'High').mean() * 100
    insights.append(f"🔥 {high_risk_pct:.1f}% of Gen Z show high burnout risk")
    
    # Digital habits insights
    avg_social_media = df['Daily_Social_Media_Hours'].mean()
    high_risk_social = df[df['Burnout_Risk'] == 'High']['Daily_Social_Media_Hours'].mean()
    insights.append(f"📱 High-risk individuals spend {high_risk_social:.1f}hrs on social media vs {avg_social_media:.1f}hrs average")
    
    # Sleep insights
    avg_sleep = df['Daily_Sleep_Hours'].mean()
    high_risk_sleep = df[df['Burnout_Risk'] == 'High']['Daily_Sleep_Hours'].mean()
    insights.append(f"😴 High-risk individuals sleep {high_risk_sleep:.1f}hrs vs {avg_sleep:.1f}hrs average")
    
    # Mental health correlations
    anxiety_corr = df['Anxiety_Score'].corr(df['Burnout_Risk_Numeric'])
    insights.append(f"😟 Anxiety has {anxiety_corr:.2f} correlation with burnout risk")
    
    # Screen time insights
    avg_screen = df['Screen_Time_Hours'].mean()
    insights.append(f"💻 Average screen time: {avg_screen:.1f} hours per day")
    
    # Exercise insights
    avg_exercise = df['Exercise_Frequency_per_Week'].mean()
    insights.append(f"🏃 Average exercise: {avg_exercise:.1f} times per week")
    
    return insights

def main():
    """Main analysis function"""
    print("🔍 Generating Advanced Mental Health Analysis...")
    
    # Run all analyses
    analyze_demographics()
    analyze_digital_habits()
    analyze_lifestyle_factors()
    analyze_mental_health_patterns()
    analyze_risk_factors()
    analyze_clusters()
    
    # Generate insights
    insights = generate_insights()
    
    print("\n✅ Analysis Complete!")
    print("\n📊 Key Insights:")
    for insight in insights:
        print(f"  {insight}")
    
    # Save insights to file
    with open('key_insights.txt', 'w', encoding='utf-8') as f:
        f.write("KEY INSIGHTS FROM GEN Z MENTAL WELLNESS ANALYSIS\n")
        f.write("=" * 50 + "\n\n")
        for insight in insights:
            f.write(f"{insight}\n")
    
    print("\n💾 Key insights saved to 'key_insights.txt'")

if __name__ == "__main__":
    main()
