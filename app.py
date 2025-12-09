
import streamlit as st
import pandas as pd
import pickle
import numpy as np
from newspaper import Article
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import json
import hashlib
from datetime import datetime

# Import your preprocessing and feature extraction classes
from sentiment_analyzer import SentimentAnalyzer
from data_collection import DataCollector

# Page config
st.set_page_config(
    page_title="News Mood Predictor",
    page_icon="📰",
    layout="wide"
)

# Load models
@st.cache_resource
def load_models():
    with open('models/best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/feature_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    return model, scaler, tfidf

model, scaler, tfidf_vectorizer = load_models()

# Cache system
class NewsCache:
    def __init__(self, cache_file='cache/news_cache.json'):
        self.cache_file = cache_file
        self.cache = self._load_cache()
    
    def _load_cache(self):
        try:
            with open(self.cache_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
    
    def get_cache_key(self, url):
        return hashlib.md5(url.encode()).hexdigest()
    
    def get(self, url):
        key = self.get_cache_key(url)
        return self.cache.get(key)
    
    def set(self, url, result):
        key = self.get_cache_key(url)
        self.cache[key] = {
            'result': result,
            'timestamp': str(datetime.now())
        }
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f, indent=2)

cache = NewsCache()
analyzer = SentimentAnalyzer()

# Title
st.title("📰 News Mood Prediction System")
st.markdown("Analyze the emotional impact of news articles using NLP and Machine Learning")

# Sidebar
st.sidebar.header("About")
st.sidebar.info(
    "This system uses classical ML techniques (Logistic Regression, "
    "Naive Bayes, Random Forest) combined with NLP features to predict "
    "the emotional mood readers might experience."
)

st.sidebar.header("Features")
st.sidebar.markdown("""
- **Sentiment Analysis**: VADER & TextBlob
- **Toxicity Detection**: Detoxify
- **Emotion Classification**: NRC Lexicon
- **Feature Engineering**: 500+ features including TF-IDF
- **Caching**: Stores analyzed articles for fast retrieval
""")

# Main interface
tab1, tab2, tab3 = st.tabs(["🔍 Analyze Article", "📊 Model Performance", "🗂️ Cache Stats"])

with tab1:
    input_type = st.radio("Choose input method:", ["Enter URL", "Paste Text"])
    
    if input_type == "Enter URL":
        url = st.text_input("Enter news article URL:")
        
        if st.button("Analyze Article"):
            if url:
                # Check cache
                cached_result = cache.get(url)
                
                if cached_result:
                    st.success("✓ Retrieved from cache!")
                    result = cached_result['result']
                else:
                    with st.spinner("Fetching and analyzing article..."):
                        # Scrape article
                        try:
                            article = Article(url)
                            article.download()
                            article.parse()
                            
                            text = article.text
                            title = article.title
                            
                            # Analyze
                            result = analyzer.analyze(text, title)
                            
                            # Cache
                            cache.set(url, result)
                            
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
                            result = None
                
                if result:
                    # Display results
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Predicted Mood", result['mood'])
                        st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                    
                    with col2:
                        st.metric("Sentiment Score", f"{result['sentiment']:.2f}")
                        st.metric("Toxicity", f"{result['toxicity']*100:.1f}%")
                    
                    with col3:
                        st.metric("Subjectivity", f"{result['subjectivity']:.2f}")
                        st.metric("Word Count", result['word_count'])
                    
                    # Mood distribution
                    st.subheader("Mood Probability Distribution")
                    fig = go.Figure(data=[
                        go.Bar(
                            x=list(result['mood_probabilities'].keys()),
                            y=list(result['mood_probabilities'].values()),
                            marker_color='lightblue'
                        )
                    ])
                    fig.update_layout(
                        xaxis_title="Mood",
                        yaxis_title="Probability",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Summary
                    st.subheader("Article Summary")
                    st.write(result['summary'])
                    
                    # Key phrases
                    st.subheader("Key Emotional Phrases")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Positive Phrases:**")
                        for phrase in result['positive_phrases'][:5]:
                            st.markdown(f"- {phrase}")
                    
                    with col2:
                        st.markdown("**Negative Phrases:**")
                        for phrase in result['negative_phrases'][:5]:
                            st.markdown(f"- {phrase}")
                    
                    # Word cloud
                    st.subheader("Word Cloud")
                    wordcloud = WordCloud(width=800, height=400, 
                                         background_color='white').generate(text)
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)

with tab2:
    st.header("Model Performance Metrics")
    
    # Load performance data
    st.image('visualizations/model_comparison.png')
    st.image('visualizations/confusion_matrix_lr.png')
    st.image('visualizations/feature_importance_rf.png')

with tab3:
    st.header("Cache Statistics")
    
    stats = {
        'Total Cached Articles': len(cache.cache),
        'Cache File Size': f"{os.path.getsize(cache.cache_file) / 1024:.2f} KB"
    }
    
    col1, col2 = st.columns(2)
    col1.metric("Cached Articles", stats['Total Cached Articles'])
    col2.metric("Cache Size", stats['Cache File Size'])
    
    if st.button("Clear Cache"):
        cache.cache = {}
        cache._save_cache()
        st.success("Cache cleared!")
