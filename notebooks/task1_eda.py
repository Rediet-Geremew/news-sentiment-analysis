"""
Task 1: Exploratory Data Analysis - Financial News Dataset
Nova Financial Solutions - Week 1 Challenge
Run with: python notebooks/task1_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# NLP libraries
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import os

# Download NLTK data
for resource in ['punkt', 'stopwords', 'punkt_tab']:
    try:
        nltk.download(resource, quiet=True)
    except:
        pass

# Create directories
os.makedirs('../reports/figures', exist_ok=True)
os.makedirs('../data/processed', exist_ok=True)

print("="*80)
print("TASK 1: EXPLORATORY DATA ANALYSIS")
print("Nova Financial Solutions - News Sentiment Analysis")
print("="*80)

# Check if data exists
csv_path = '../data/raw/finspid_news.csv'
if os.path.exists(csv_path):
    print(f"\n✓ Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df):,} headlines")
else:
    print(f"\n⚠️ Data file not found at {csv_path}")
    print("  Creating sample data for demonstration...")
    
    # Create sample data for demonstration
    np.random.seed(42)
    n_samples = 1000
    
    stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'V', 'JNJ']
    publishers = ['Reuters', 'Bloomberg', 'CNBC', 'WSJ', 'Benzinga', 'SeekingAlpha']
    
    headlines = [
        "Stock hits all-time high on record earnings",
        "Company announces new product launch",
        "Shares plunge after disappointing results",
        "Analyst upgrades stock to buy",
        "FDA approves new drug application",
        "Merger talks between major companies",
        "CEO steps down effective immediately",
        "Company beats earnings expectations",
        "Supply chain issues impact production",
        "Partnership announced with tech giant"
    ]
    
    dates = pd.date_range(start='2024-01-01', end='2025-12-31', freq='H')
    
    df = pd.DataFrame({
        'headline': np.random.choice(headlines, n_samples),
        'publisher': np.random.choice(publishers, n_samples),
        'date': np.random.choice(dates, n_samples),
        'stock': np.random.choice(stocks, n_samples)
    })
    print(f"  Created {len(df):,} sample headlines for demonstration")

# Data preprocessing
df['date'] = pd.to_datetime(df['date'], utc=True)
df['date_est'] = df['date'].dt.tz_convert('America/New_York')
df['date_only'] = df['date_est'].dt.date
df['hour'] = df['date_est'].dt.hour
df['day_of_week'] = df['date_est'].dt.day_name()
df['month'] = df['date_est'].dt.month
df['year'] = df['date_est'].dt.year

# Headline metrics
df['headline_length'] = df['headline'].str.len()
df['word_count'] = df['headline'].str.split().str.len()

print("\n" + "="*60)
print("DESCRIPTIVE STATISTICS")
print("="*60)
print(f"\nHeadline Length (characters):")
print(f"  Mean: {df['headline_length'].mean():.1f}")
print(f"  Median: {df['headline_length'].median():.1f}")
print(f"  Std: {df['headline_length'].std():.1f}")
print(f"  Min: {df['headline_length'].min()}")
print(f"  Max: {df['headline_length'].max()}")

print(f"\nWord Count:")
print(f"  Mean: {df['word_count'].mean():.1f}")
print(f"  Median: {df['word_count'].median():.1f}")

# Publisher analysis
print("\n" + "="*60)
print("PUBLISHER ANALYSIS")
print("="*60)
publisher_counts = df['publisher'].value_counts().head(10)
print("\nTop 10 Publishers:")
for i, (pub, count) in enumerate(publisher_counts.items(), 1):
    print(f"  {i}. {str(pub)[:30]:30s}: {count:5,d} articles")

# Time series analysis
print("\n" + "="*60)
print("TIME SERIES ANALYSIS")
print("="*60)

daily_volume = df.groupby('date_only').size()
print(f"\nDaily News Volume:")
print(f"  Mean: {daily_volume.mean():.1f} articles/day")
print(f"  Max: {daily_volume.max()} articles")

hourly_volume = df.groupby('hour').size()
peak_hour = hourly_volume.idxmax()
print(f"\nPeak Publishing Hour: {peak_hour}:00 EST ({hourly_volume.max():,} articles)")

dow_volume = df.groupby('day_of_week').size()
print(f"\nBusiest Day: {dow_volume.idxmax()}")

# Stock analysis
print("\n" + "="*60)
print("STOCK COVERAGE")
print("="*60)
stock_counts = df['stock'].value_counts().head(10)
print("\nTop 10 Stocks:")
for i, (stock, count) in enumerate(stock_counts.items(), 1):
    print(f"  {i}. {stock}: {count:5,d} articles")

# Topic modeling
print("\n" + "="*60)
print("TOPIC MODELING (TF-IDF)")
print("="*60)

stop_words = set(stopwords.words('english'))
finance_stopwords = {'said', 'says', 'will', 'can', 'may', 'would', 'get'}
stop_words.update(finance_stopwords)

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    try:
        tokens = word_tokenize(text)
    except:
        tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)

df['clean_headline'] = df['headline'].apply(preprocess_text)

# TF-IDF
tfidf = TfidfVectorizer(max_features=20, stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['clean_headline'])
feature_names = tfidf.get_feature_names_out()

print("\nTop 20 Keywords:")
for i, keyword in enumerate(feature_names, 1):
    print(f"  {i:2d}. {keyword}")

# Create visualizations
print("\n" + "="*60)
print("GENERATING VISUALIZATIONS")
print("="*60)

# Set style
plt.style.use('seaborn-v0-8-darkgrid')
sns.set_palette("husl")

# Figure 1: Headline Length Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df['headline_length'], bins=50, alpha=0.7, color='steelblue', edgecolor='black')
axes[0].axvline(df['headline_length'].mean(), color='red', linestyle='--', 
                label=f"Mean: {df['headline_length'].mean():.0f}")
axes[0].set_xlabel('Headline Length (characters)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of Headline Lengths')
axes[0].legend()

top_10_stocks = df['stock'].value_counts().head(10).index
stock_lengths = [df[df['stock'] == stock]['headline_length'] for stock in top_10_stocks]
axes[1].boxplot(stock_lengths, labels=top_10_stocks, patch_artist=True)
axes[1].set_xlabel('Stock Symbol')
axes[1].set_ylabel('Headline Length (characters)')
axes[1].set_title('Headline Length by Top 10 Stocks')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('../reports/figures/headline_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Figure 1: Headline Distribution")

# Figure 2: Publisher Analysis
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

top_10_pubs = publisher_counts.head(10)
axes[0].barh(range(len(top_10_pubs)), top_10_pubs.values, color='coral', alpha=0.7)
axes[0].set_yticks(range(len(top_10_pubs)))
axes[0].set_yticklabels([p[:30] for p in top_10_pubs.index])
axes[0].set_xlabel('Number of Articles')
axes[0].set_title('Top 10 Most Active Publishers')
axes[0].invert_yaxis()

other_count = publisher_counts.iloc[10:].sum() if len(publisher_counts) > 10 else 0
if other_count > 0:
    pie_data = pd.concat([publisher_counts.iloc[:9], pd.Series({'Others': other_count})])
else:
    pie_data = publisher_counts
axes[1].pie(pie_data.values, labels=pie_data.index, autopct='%1.1f%%')
axes[1].set_title('Publisher Market Share')

plt.tight_layout()
plt.savefig('../reports/figures/publisher_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Figure 2: Publisher Analysis")

# Figure 3: Time Series Patterns
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Daily volume
if len(daily_volume) > 0:
    axes[0,0].plot(list(daily_volume.index), daily_volume.values, alpha=0.7, linewidth=0.8)
    axes[0,0].axhline(y=daily_volume.mean(), color='red', linestyle='--', 
                      label=f"Mean: {daily_volume.mean():.1f}")
    axes[0,0].set_xlabel('Date')
    axes[0,0].set_ylabel('Articles')
    axes[0,0].set_title('Daily News Volume')
    axes[0,0].legend()

# Hourly
axes[1,0].bar(hourly_volume.index, hourly_volume.values, color='teal', alpha=0.7)
axes[1,0].axvline(x=peak_hour, color='red', linestyle='--', label=f'Peak: {peak_hour}:00')
axes[1,0].set_xlabel('Hour of Day (EST)')
axes[1,0].set_ylabel('Articles')
axes[1,0].set_title('News Distribution by Hour')
axes[1,0].legend()

# Day of week
ordered_days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_volume = dow_volume.reindex(ordered_days)
colors_dow = ['#1f77b4' if day not in ['Saturday', 'Sunday'] else '#ff7f0e' for day in dow_volume.index]
axes[1,1].bar(dow_volume.index, dow_volume.values, color=colors_dow, alpha=0.7)
axes[1,1].set_xlabel('Day of Week')
axes[1,1].set_ylabel('Articles')
axes[1,1].set_title('News Distribution by Day of Week')
axes[1,1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('../reports/figures/time_series_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Figure 3: Time Series Analysis")

# Summary
print("\n" + "="*60)
print("EDA SUMMARY")
print("="*60)
print(f"\nTotal Headlines: {len(df):,}")
print(f"Unique Stocks: {df['stock'].nunique()}")
print(f"Unique Publishers: {df['publisher'].nunique()}")
print(f"Date Range: {df['date_only'].min()} to {df['date_only'].max()}")
print(f"Peak Publishing Hour: {peak_hour}:00 EST")
print(f"Busiest Day: {dow_volume.idxmax()}")
print(f"Top Publisher: {publisher_counts.index[0]}")
print(f"Top Stock: {stock_counts.index[0]}")
print(f"Top Keyword: {feature_names[0] if len(feature_names) > 0 else 'N/A'}")

# Save processed data
df.to_parquet('../data/processed/news_processed.parquet')
print(f"\n✓ Processed data saved to: data/processed/news_processed.parquet")

print("\n" + "="*60)
print("✅ TASK 1 COMPLETED SUCCESSFULLY")
print("="*60)
print("\nOutput files:")
print("  • reports/figures/headline_distribution.png")
print("  • reports/figures/publisher_analysis.png")
print("  • reports/figures/time_series_analysis.png")
print("  • data/processed/news_processed.parquet")
