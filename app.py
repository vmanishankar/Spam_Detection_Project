import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import subprocess

# Set page config
st.set_page_config(
    page_title="SpamShield AI - Intelligent Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    
    /* Global Card styling */
    .css-1r6g72d, .stApp {
        background-color: #0F172A;
    }
    
    .card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
    }
    
    /* Spam warning card */
    .spam-card {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.2) 0%, rgba(220, 38, 38, 0.05) 100%);
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 12px;
        padding: 25px;
        margin-bottom: 20px;
    }
    
    /* Ham safe card */
    .ham-card {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.2) 0%, rgba(22, 163, 74, 0.05) 100%);
        border: 1px solid rgba(34, 197, 94, 0.4);
        border-radius: 12px;
        padding: 25px;
        margin-bottom: 20px;
    }
    
    .title-gradient {
        background: -webkit-linear-gradient(45deg, #38BDF8, #818CF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    .highlight-box {
        background-color: #1E293B;
        border-left: 4px solid #6366F1;
        padding: 15px;
        border-radius: 4px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to run training scripts
def train_model_ui():
    with st.spinner("Downloading dataset..."):
        dl_res = subprocess.run(["python3", "src/download_data.py"], capture_output=True, text=True)
        st.code(dl_res.stdout)
        
    with st.spinner("Training model..."):
        train_res = subprocess.run(["python3", "src/train.py"], capture_output=True, text=True)
        st.code(train_res.stdout)
        
    st.success("Model trained successfully! Loading metrics...")

# Load models and metrics helper
@st.cache_resource
def load_ml_assets():
    model_path = os.path.join("models", "model.joblib")
    vectorizer_path = os.path.join("models", "vectorizer.joblib")
    metrics_path = os.path.join("models", "metrics.json")
    
    if os.path.exists(model_path) and os.path.exists(vectorizer_path) and os.path.exists(metrics_path):
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        return model, vectorizer, metrics
    return None, None, None

# Highlighter logic based on features
def highlight_message(message, model, vectorizer):
    vocab = vectorizer.vocabulary_
    words = message.split()
    highlighted = []
    
    if hasattr(model, 'coef_'):
        coefs = model.coef_[0]
        for word in words:
            clean = word.strip(".,!?;:()[]\"'").lower()
            if clean in vocab:
                idx = vocab[clean]
                weight = coefs[idx]
                if weight > 0.15:
                    # Spam indicator
                    opacity = min(0.2 + abs(weight)*0.2, 0.9)
                    highlighted.append(f'<span style="background-color: rgba(239, 68, 68, {opacity}); color: #FFFFFF; padding: 2px 6px; border-radius: 4px; font-weight: 500; font-family: sans-serif;">{word}</span>')
                elif weight < -0.15:
                    # Ham indicator
                    opacity = min(0.2 + abs(weight)*0.2, 0.9)
                    highlighted.append(f'<span style="background-color: rgba(34, 197, 94, {opacity}); color: #FFFFFF; padding: 2px 6px; border-radius: 4px; font-weight: 500; font-family: sans-serif;">{word}</span>')
                else:
                    highlighted.append(word)
            else:
                highlighted.append(word)
    else:
        # Naive Bayes fallback using log prob differences
        spam_prob = model.feature_log_prob_[1]
        ham_prob = model.feature_log_prob_[0]
        diff = spam_prob - ham_prob
        for word in words:
            clean = word.strip(".,!?;:()[]\"'").lower()
            if clean in vocab:
                idx = vocab[clean]
                weight = diff[idx]
                if weight > 0.5:
                    highlighted.append(f'<span style="background-color: rgba(239, 68, 68, 0.5); color: #FFFFFF; padding: 2px 6px; border-radius: 4px;">{word}</span>')
                elif weight < -0.5:
                    highlighted.append(f'<span style="background-color: rgba(34, 197, 94, 0.5); color: #FFFFFF; padding: 2px 6px; border-radius: 4px;">{word}</span>')
                else:
                    highlighted.append(word)
            else:
                highlighted.append(word)
    return " ".join(highlighted)

# Main App Header
st.markdown("<h1 style='text-align: center; margin-bottom: 0;'><span class='title-gradient'>🛡️ SpamShield AI</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94A3B8; font-size: 1.15rem; margin-top: 5px; margin-bottom: 40px;'>Intelligent Message Analysis & Spam Filtering Platform</p>", unsafe_allow_html=True)

# Try loading the assets
model, vectorizer, metrics = load_ml_assets()

# Sidebar Setup
with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/security-shield.png", width=90)
    st.markdown("### Model Control Center")
    st.markdown("---")
    
    if model is None:
        st.warning("⚠️ No model has been trained yet!")
        if st.button("🚀 Train Model Now", use_container_width=True):
            train_model_ui()
            st.rerun()
    else:
        st.success("✅ Model is loaded & ready!")
        st.info(f"Classifier: **{metrics.get('best_model_name', 'Linear Model')}**")
        st.info(f"Vocab size: **{metrics.get('vocabulary_size', 0):,} features**")
        
        st.markdown("---")
        st.markdown("### Retrain System")
        if st.button("🔄 Force Re-train Model", use_container_width=True):
            train_model_ui()
            st.cache_resource.clear()
            st.rerun()
            
    st.markdown("---")
    st.markdown("Designed with 💻 using **Python** & **scikit-learn**.")

# Layout setting: Tabs
if model is not None:
    tab1, tab2, tab3 = st.tabs(["🛡️ Scan Messages", "📊 Data & Model Insights", "ℹ️ How it Works"])
    
    # ------------------- TAB 1: Scan Messages -------------------
    with tab1:
        st.markdown("### Test the Spam Detection Model")
        st.write("Type or paste any SMS/Email message below to analyze its spam likelihood in real-time.")
        
        # Presets selection
        st.markdown("##### 💡 Try out standard examples:")
        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        
        example_spam_1 = "URGENT! You have won a 1-week FREE membership to our £100,000 prize club! Reply CLAIM to 81010 now!"
        example_spam_2 = "Congratulations! Your credit card has approved a free balance transfer of $5000. Go to http://bit.ly/cc-safe to claim."
        example_ham_1 = "Hey, are we still meeting for coffee at 3 PM today? Let me know if you can make it."
        example_ham_2 = "Did you get a chance to finish the quarterly performance review? Need it by end of day."
        
        selected_message = ""
        if col_p1.button("🎰 Prize Winner Spam", use_container_width=True):
            selected_message = example_spam_1
        if col_p2.button("💳 Bank Transfer Spam", use_container_width=True):
            selected_message = example_spam_2
        if col_p3.button("☕ Casual Meeting Ham", use_container_width=True):
            selected_message = example_ham_1
        if col_p4.button("💼 Office Request Ham", use_container_width=True):
            selected_message = example_ham_2
            
        # Text input area
        user_input = st.text_area(
            "Enter message text below:", 
            value=selected_message,
            placeholder="Type your message here...",
            height=150
        )
        
        if user_input.strip() != "":
            # Make prediction
            vec_input = vectorizer.transform([user_input])
            prediction = model.predict(vec_input)[0]
            probs = model.predict_proba(vec_input)[0]
            spam_prob = probs[1]
            ham_prob = probs[0]
            
            st.markdown("### Analysis Results")
            
            col_res_l, col_res_r = st.columns([2, 1])
            
            with col_res_l:
                if prediction == 1:
                    st.markdown(f"""
                    <div class="spam-card">
                        <h3 style="color: #EF4444; margin-top: 0;">🚨 SPAM DETECTED</h3>
                        <p style="font-size: 1.1rem; line-height: 1.5;">This message matches spam patterns and looks suspicious. Do NOT click any links or reply to the sender.</p>
                        <h4 style="margin-bottom: 5px; color: #EF4444;">Spam Confidence: {spam_prob*100:.2f}%</h4>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="ham-card">
                        <h3 style="color: #22C55E; margin-top: 0;">✅ SAFE / HAM</h3>
                        <p style="font-size: 1.1rem; line-height: 1.5;">This message appears normal. It doesn't contain standard phishing or high-urgency marketing language.</p>
                        <h4 style="margin-bottom: 5px; color: #22C55E;">Legitimate Confidence: {ham_prob*100:.2f}%</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    
                st.markdown("#### Message Word Highlighting")
                st.write("Spam signal contribution key: <span style='background-color: rgba(239, 68, 68, 0.4); padding: 2px 6px; border-radius: 4px;'>Spam-prone word</span> | <span style='background-color: rgba(34, 197, 94, 0.4); padding: 2px 6px; border-radius: 4px;'>Ham-prone word</span>", unsafe_allow_html=True)
                
                # Render highlighted message
                highlighted_html = highlight_message(user_input, model, vectorizer)
                st.markdown(f"""
                <div class="highlight-box" style="font-size: 1.15rem; line-height: 1.8; letter-spacing: 0.3px;">
                    {highlighted_html}
                </div>
                """, unsafe_allow_html=True)
                
            with col_res_r:
                st.markdown("#### Probability Spectrum")
                
                # Gauge representation using standard streamlit charts
                fig, ax = plt.subplots(figsize=(4, 3), facecolor='#0F172A')
                ax.set_facecolor('#0F172A')
                
                # Simple bar
                y_pos = np.arange(2)
                performance = [ham_prob, spam_prob]
                colors = ['#22C55E', '#EF4444']
                
                bars = ax.barh(y_pos, performance, align='center', color=colors, height=0.5)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(['Ham', 'Spam'], color='#F8FAFC', fontsize=12)
                ax.invert_yaxis()  # labels read top-to-bottom
                ax.set_xlabel('Probability Score', color='#94A3B8')
                ax.set_xlim(0, 1.0)
                
                # Style ticks and spines
                ax.tick_params(colors='#94A3B8')
                for spine in ax.spines.values():
                    spine.set_color('#1E293B')
                    
                # Add values on top of bars
                for bar in bars:
                    width = bar.get_width()
                    ax.text(width - 0.2 if width > 0.3 else width + 0.05, 
                            bar.get_y() + bar.get_height()/2, 
                            f'{width*100:.1f}%', 
                            ha='center', va='center', 
                            color='white', fontweight='bold')
                            
                st.pyplot(fig)
                
    # ------------------- TAB 2: Insights & Analytics -------------------
    with tab2:
        st.markdown("### Model Performance & Dataset Insights")
        
        # Load dataset to show stats
        csv_path = os.path.join("data", "spam.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df['message_len'] = df['message'].astype(str).apply(len)
            
            # Row of Metrics
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            
            best_model_name = metrics.get('best_model_name', 'Logistic Regression')
            nb_metrics = metrics['metrics'].get('Multinomial Naive Bayes', {})
            lr_metrics = metrics['metrics'].get('Logistic Regression', {})
            active_metrics = metrics['metrics'].get(best_model_name, {})
            
            m_col1.metric("Selected Model", best_model_name)
            m_col2.metric("Accuracy Score", f"{active_metrics.get('accuracy', 0)*100:.2f}%")
            m_col3.metric("Precision (No False Alarms)", f"{active_metrics.get('precision', 0)*100:.2f}%")
            m_col4.metric("Recall (Spam Caught)", f"{active_metrics.get('recall', 0)*100:.2f}%")
            
            st.markdown("---")
            
            # Data distribution columns
            col_an_l, col_an_r = st.columns(2)
            
            with col_an_l:
                st.markdown("#### Message Length Distribution")
                st.write("Spam messages generally contain more words and characters to pressure users and include contact details.")
                
                fig, ax = plt.subplots(figsize=(6, 4), facecolor='#0F172A')
                ax.set_facecolor('#0F172A')
                
                # Plot density distributions
                sns.kdeplot(data=df[df['label'] == 'ham'], x='message_len', label='Ham (Safe)', fill=True, color='#22C55E', ax=ax)
                sns.kdeplot(data=df[df['label'] == 'spam'], x='message_len', label='Spam', fill=True, color='#EF4444', ax=ax)
                
                ax.set_xlim(0, 250) # Clip long outliers for visibility
                ax.set_title("Message Length Comparison", color='#F8FAFC')
                ax.set_xlabel("Number of Characters", color='#94A3B8')
                ax.set_ylabel("Density", color='#94A3B8')
                ax.tick_params(colors='#94A3B8')
                ax.legend(facecolor='#1E293B', labelcolor='#F8FAFC')
                for spine in ax.spines.values():
                    spine.set_color('#1E293B')
                    
                st.pyplot(fig)
                
            with col_an_r:
                st.markdown("#### Spam Class Imbalance")
                st.write("Real-world message datasets are heavily imbalanced. Our model is trained on this exact distribution:")
                
                fig, ax = plt.subplots(figsize=(5, 4), facecolor='#0F172A')
                ax.set_facecolor('#0F172A')
                
                counts = df['label'].value_counts()
                ax.pie(counts, labels=['Ham (Legit)', 'Spam'], autopct='%1.1f%%', 
                       colors=['#22C55E', '#EF4444'], textprops={'color': '#F8FAFC', 'fontsize': 12}, 
                       startangle=90, pctdistance=0.7)
                       
                # Draw center circle to make it a donut
                centre_circle = plt.Circle((0,0),0.50,fc='#0F172A')
                fig.gca().add_artist(centre_circle)
                
                ax.axis('equal')
                st.pyplot(fig)
                
            st.markdown("---")
            
            # Word Importance list
            st.markdown("#### Top Keyword Predictors")
            st.write("These are the vocabulary terms that carry the strongest weight during inference classification.")
            
            col_w_l, col_w_r = st.columns(2)
            
            with col_w_l:
                st.markdown("##### 🚨 Top Spam Predictors")
                top_spam = metrics.get('top_spam_words', [])[:10]
                if top_spam:
                    words = [w[0] for w in top_spam]
                    weights = [w[1] for w in top_spam]
                    
                    fig, ax = plt.subplots(figsize=(6, 4), facecolor='#0F172A')
                    ax.set_facecolor('#0F172A')
                    ax.barh(words, weights, color='#EF4444')
                    ax.invert_yaxis()
                    ax.set_title("Spam Coefficients", color='#F8FAFC')
                    ax.tick_params(colors='#94A3B8')
                    for spine in ax.spines.values():
                        spine.set_color('#1E293B')
                    st.pyplot(fig)
                    
            with col_w_r:
                st.markdown("##### ✅ Top Ham Predictors")
                top_ham = metrics.get('top_ham_words', [])[:10]
                if top_ham:
                    words = [w[0] for w in top_ham]
                    # Invert ham weights if negative for display
                    weights = [abs(w[1]) for w in top_ham]
                    
                    fig, ax = plt.subplots(figsize=(6, 4), facecolor='#0F172A')
                    ax.set_facecolor('#0F172A')
                    ax.barh(words, weights, color='#22C55E')
                    ax.invert_yaxis()
                    ax.set_title("Ham Coefficients (Absolute Weight)", color='#F8FAFC')
                    ax.tick_params(colors='#94A3B8')
                    for spine in ax.spines.values():
                        spine.set_color('#1E293B')
                    st.pyplot(fig)
        else:
            st.info("Please run dataset download script to view analytics.")
            
    # ------------------- TAB 3: How It Works -------------------
    with tab3:
        st.markdown("### How the Spam Detection System Works")
        
        st.markdown("""
        Our AI filter analyzes message content using **Natural Language Processing (NLP)** and **Supervised Machine Learning**. 
        Here is the step-by-step lifecycle of a scanned message:
        
        1. **Text Preprocessing & Tokenization**
           - The message is converted to lowercase.
           - English stop words (like *'and'*, *'the'*, *'is'*) are filtered out to focus on meaning-bearing terms.
           - Words are split into individual tokens and adjacent word-pairs (bigrams).
           
        2. **Numerical Vectorization (TF-IDF)**
           - We use **Term Frequency-Inverse Document Frequency (TF-IDF)** to convert text strings into numerical vectors.
           - *Term Frequency* values represent how often a word occurs in the message.
           - *Inverse Document Frequency* dampens the importance of words that appear too frequently across the entire corpus (e.g., words like *'get'* or *'now'*), highlighting rare and highly discriminative words (e.g., *'txt'*, *'winner'*, *'claim'*).
           
        3. **Classification Inference**
           - A mathematical model (e.g., **Logistic Regression** or **Naive Bayes**) computes the dot product of the input vector and the trained coefficients.
           - The final score is passed through a sigmoid probability function to generate a spam score between 0% and 100%.
           - If the score crosses the **50% decision boundary**, the message is classified as **SPAM**.
           
        4. **Visual Interpretability (Explainable AI)**
           - By analyzing the coefficients of the active model, the system highlights individual words to show why it reached its conclusion.
           - Words highlighted in **Red** pushed the probability towards a Spam verdict.
           - Words highlighted in **Green** anchored the classification in Ham (Safe).
        """)
        
        st.markdown("#### Comparative Performance Chart")
        
        nb_metrics = metrics['metrics'].get('Multinomial Naive Bayes', {})
        lr_metrics = metrics['metrics'].get('Logistic Regression', {})
        
        model_compare = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'] * 2,
            'Model': ['Naive Bayes'] * 4 + ['Logistic Regression'] * 4,
            'Score': [
                nb_metrics.get('accuracy', 0), nb_metrics.get('precision', 0), nb_metrics.get('recall', 0), nb_metrics.get('f1_score', 0),
                lr_metrics.get('accuracy', 0), lr_metrics.get('precision', 0), lr_metrics.get('recall', 0), lr_metrics.get('f1_score', 0)
            ]
        })
        
        fig, ax = plt.subplots(figsize=(8, 4), facecolor='#0F172A')
        ax.set_facecolor('#0F172A')
        sns.barplot(data=model_compare, x='Metric', y='Score', hue='Model', palette=['#6366F1', '#38BDF8'], ax=ax)
        
        ax.set_ylim(0.8, 1.05)
        ax.set_title("Classifier Comparison On Validation Set", color='#F8FAFC')
        ax.tick_params(colors='#94A3B8')
        ax.legend(facecolor='#1E293B', labelcolor='#F8FAFC', loc='lower right')
        for spine in ax.spines.values():
            spine.set_color('#1E293B')
            
        st.pyplot(fig)
else:
    st.info("👈 Please start by training the model in the control panel on the left.")
