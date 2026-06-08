import os
import urllib.request
import pandas as pd

def download_dataset():
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    dest_path = os.path.join(data_dir, "sms_raw.tsv")
    csv_path = os.path.join(data_dir, "spam.csv")
    
    print(f"Downloading dataset from: {url}")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"Saved raw dataset to: {dest_path}")
        
        # Load the tsv file
        df = pd.read_csv(dest_path, sep='\t', header=None, names=['label', 'message'])
        
        # Simple data cleaning: remove nulls or duplicates
        initial_len = len(df)
        df = df.dropna().drop_duplicates()
        print(f"Loaded raw dataset. Cleaned duplicates/nulls: {initial_len} -> {len(df)} rows.")
        
        # Save to csv
        df.to_csv(csv_path, index=False)
        print(f"Cleaned dataset saved to: {csv_path}")
        
        # Print dataset statistics
        spam_count = (df['label'] == 'spam').sum()
        ham_count = (df['label'] == 'ham').sum()
        print("\nDataset Summary:")
        print(f"  Total Messages: {len(df)}")
        print(f"  Spam: {spam_count} ({spam_count/len(df)*100:.2f}%)")
        print(f"  Ham (Not Spam): {ham_count} ({ham_count/len(df)*100:.2f}%)")
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        # Fallback to local toy dataset if download fails
        print("Creating a fallback local dataset for backup...")
        create_fallback_data(csv_path)

def create_fallback_data(dest_path):
    # A tiny high-quality set of messages to ensure training can run even if user is offline
    fallback_data = [
        ("spam", "URGENT! You have won a 1-week FREE membership to our £100,000 prize club! Reply CLAIM to 81010."),
        ("spam", "Free entry in 2 a weekly competition to win FA Cup final tickets 21st May 2005. Text FA to 87121 to receive entry question."),
        ("spam", "Congratulations! You won a brand new iPhone. Call 08000930705 to claim your award today!"),
        ("spam", "WINNER! You are selected for a free cash prize of £1000. Text CASH to 88088 to redeem."),
        ("spam", "Double your income from home. Guaranteed money-making scheme. Click http://scam.link now."),
        ("ham", "Hey, are you coming over to watch the movie tonight? Let me know."),
        ("ham", "I'm going to the grocery store. Do you need anything?"),
        ("ham", "Call me when you are free, I need to ask you about the homework."),
        ("ham", "Haha ok, see you in school tomorrow. Have a great evening!"),
        ("ham", "Yes, the meeting is scheduled for 10 AM in the main conference room."),
        ("ham", "Can you send me the report by tonight? Thanks."),
        ("ham", "Sure, no problem. I'll get on it right away."),
    ] * 20 # duplicate to have enough for train/test split
    df = pd.DataFrame(fallback_data, columns=['label', 'message'])
    df.to_csv(dest_path, index=False)
    print(f"Fallback dataset created with {len(df)} records at: {dest_path}")

if __name__ == "__main__":
    download_dataset()
