import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import joblib

def load_data(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please run download_data.py first.")
    df = pd.read_csv(filepath)
    print(f"Loaded dataset from {filepath} with {len(df)} records.")
    return df

def train_and_evaluate():
    # Load dataset
    csv_path = os.path.join("data", "spam.csv")
    df = load_data(csv_path)
    
    # Check for empty columns or formatting issues
    df['message'] = df['message'].fillna('')
    
    X = df['message']
    # Map label to binary: ham=0, spam=1
    y = df['label'].map({'ham': 0, 'spam': 1}).values
    
    # Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # Vectorizer setup: sublinear TF scaling helps damp the effect of word frequencies
    # ngram_range (1, 2) helps capture word pairs like "free cash", "win free"
    vectorizer = TfidfVectorizer(
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )
    
    print("\nVectorizing text data...")
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    # Initialize candidate models
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(C=1.0, random_state=42, max_iter=1000)
    }
    
    best_f1 = -1
    best_model_name = ""
    best_model = None
    results = {}
    
    print("\nTraining models...")
    for name, model in models.items():
        # Fit model
        model.fit(X_train_vectorized, y_train)
        
        # Predict
        preds = model.predict(X_test_vectorized)
        
        # Calculate metrics
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        
        results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        }
        
        print(f"\nModel: {name}")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f} (proportion of predicted spam that is actually spam)")
        print(f"  Recall:    {rec:.4f} (proportion of actual spam caught)")
        print(f"  F1 Score:  {f1:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, preds))
        
        # We prefer high F1 score but in spam detection, false positives (blocking legitimate emails) are worse
        # than false negatives (letting spam through). Thus high precision is critical.
        # However, F1 balances both. Let's use F1 as our selector, but we'll also print both.
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            
    print(f"\nBest model selected: {best_model_name} with F1 score of {best_f1:.4f}")
    
    # Save the directories and trained objects
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, "model.joblib")
    vectorizer_path = os.path.join(models_dir, "vectorizer.joblib")
    metrics_path = os.path.join(models_dir, "metrics.json")
    
    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Saved model to {model_path}")
    print(f"Saved vectorizer to {vectorizer_path}")
    
    # Also save some stats to display in the Streamlit app
    # Calculate word importances for features
    feature_names = np.array(vectorizer.get_feature_names_out())
    if best_model_name == "Logistic Regression":
        # Feature importances are coefficients
        coefs = best_model.coef_[0]
        # Sort coefficients
        sorted_indices = np.argsort(coefs)
        top_spam_words = [(feature_names[idx], float(coefs[idx])) for idx in sorted_indices[-30:][::-1]]
        top_ham_words = [(feature_names[idx], float(coefs[idx])) for idx in sorted_indices[:30]]
    else:
        # MultinomialNB feature log prob difference
        # log P(x_i | spam) - log P(x_i | ham)
        spam_prob = best_model.feature_log_prob_[1]
        ham_prob = best_model.feature_log_prob_[0]
        diff = spam_prob - ham_prob
        sorted_indices = np.argsort(diff)
        top_spam_words = [(feature_names[idx], float(diff[idx])) for idx in sorted_indices[-30:][::-1]]
        top_ham_words = [(feature_names[idx], float(diff[idx])) for idx in sorted_indices[:30]]

    # Store stats JSON
    stats_data = {
        "best_model_name": best_model_name,
        "metrics": results,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "top_spam_words": top_spam_words,
        "top_ham_words": top_ham_words
    }
    
    with open(metrics_path, "w") as f:
        json.dump(stats_data, f, indent=4)
    print(f"Saved performance metrics & word importances to {metrics_path}")

if __name__ == "__main__":
    train_and_evaluate()
