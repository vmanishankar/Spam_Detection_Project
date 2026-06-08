import os
import sys
import joblib

def predict_message(message):
    model_path = os.path.join("models", "model.joblib")
    vectorizer_path = os.path.join("models", "vectorizer.joblib")
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        print("Error: Trained model files not found. Please run 'python src/train.py' first.")
        sys.exit(1)
        
    # Load model and vectorizer
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    # Vectorize input
    vectorized_message = vectorizer.transform([message])
    
    # Predict
    prediction = model.predict(vectorized_message)[0]
    probabilities = model.predict_proba(vectorized_message)[0]
    
    label = "SPAM" if prediction == 1 else "HAM (Not Spam)"
    confidence = probabilities[prediction] * 100
    
    print("-" * 50)
    print(f"Message:     {message}")
    print(f"Prediction:  {label}")
    print(f"Confidence:  {confidence:.2f}%")
    print("-" * 50)
    
    # Print warning/info
    if prediction == 1:
        print("⚠️  Warning: This message shows patterns commonly associated with spam/scams.")
    else:
        print("✅ Safe: This message appears to be legitimate.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py \"<your message text>\"")
        print("Example: python src/predict.py \"URGENT! Call 08000930705 to claim your £1000 prize!\"")
        sys.exit(1)
        
    user_message = sys.argv[1]
    predict_message(user_message)
