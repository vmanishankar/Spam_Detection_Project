from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Simple training data (Spam vs. Ham/Normal)
training_messages = [
    # Spam Examples
    "URGENT! You won a 1-week FREE membership to our prize club! Reply CLAIM now.",
    "Congratulations! You won a free iPhone. Call 08000930705 to claim your award.",
    "WINNER! Selected for a free cash prize of £1000. Text CASH to 88088 to redeem.",
    "Double your income from home. Click http://scam.link now to register.",
    
    # Ham (Normal) Examples
    "Hey, are you coming over to watch the movie tonight? Let me know.",
    "I'm going to the grocery store. Do you need anything?",
    "Call me when you are free, I need to ask you about the homework.",
    "Yes, the meeting is scheduled for 10 AM in the main conference room."
]

# Labels: 1 = Spam, 0 = Ham (Normal)
training_labels = [1, 1, 1, 1, 0, 0, 0, 0]

# 2. Vectorize the text (Convert text messages into word counts)
vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(training_messages)

# 3. Train a basic Naive Bayes model
model = MultinomialNB()
model.fit(X_train, training_labels)

# 4. Interactive user interface
print("=========================================")
print("🛡️  BASIC SPAM DETECTION ENGINE ACTIVE  🛡️")
print("=========================================")
print("Type any message to classify it, or type 'exit' to quit.\n")

while True:
    user_message = input("Enter a message to scan: ")
    if user_message.strip().lower() == "exit":
        print("Goodbye!")
        break
        
    # Transform user input and predict
    vectorized_input = vectorizer.transform([user_message])
    prediction = model.predict(vectorized_input)[0]
    probabilities = model.predict_proba(vectorized_input)[0]
    
    # Display the result
    if prediction == 1:
        print(f"➡️  Result: SPAM (Confidence: {probabilities[1]*100:.1f}%)\n")
    else:
        print(f"➡️  Result: NORMAL / HAM (Confidence: {probabilities[0]*100:.1f}%)\n")
