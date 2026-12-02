"""
Email Spam Detection System Using Naive Bayes
=============================================
Converted from Email_Spam_Detection_System.ipynb
"""

# Step 1: Importing Libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


# Step 2: Loading the Dataset
df = pd.read_csv("final_spam_dataset.csv")

print("Dataset loaded successfully.")
print("Total rows and columns:", df.shape)


# Step 3: Viewing the Dataset
print("\nFirst 5 emails:")
print(df.head())

print("\nLast 5 emails:")
print(df.tail())

print("\nColumn names:", list(df.columns))
print("\nDataset information:")
df.info()


# Step 4: Data Inspection
print("\nMissing values in each column:")
print(df.isnull().sum())

# Drop rows with missing values
df = df.dropna()

print("\nTotal messages per category:")
print(df["label"].value_counts())


# Step 6: Data Preprocessing
# Convert all email text to lowercase
df["text"] = df["text"].str.lower()

print("\nSample email text after lowercase:")
print(df["text"].iloc[0][:150])


# Step 7: Splitting the Dataset
# Separate inputs (X) and labels (y)
X = df["text"]
y = df["label"]

# Split into 80% train and 20% test (no random_state)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20)

print("\nNumber of training emails:", len(X_train))
print("Number of testing emails: ", len(X_test))


# Step 8: Text Vectorization
# Convert text into word counts
vectorizer = CountVectorizer(stop_words="english")

X_train_numbers = vectorizer.fit_transform(X_train)
X_test_numbers = vectorizer.transform(X_test)

print("\nText successfully converted to numbers.")
print("Training data shape:", X_train_numbers.shape)


# Step 9: Model Training
# Create and train the Multinomial Naive Bayes model
model = MultinomialNB()
model.fit(X_train_numbers, y_train)

print("\nModel training completed successfully.")


# Step 10: Model Prediction
# Predict on test data
y_pred = model.predict(X_test_numbers)

# Compare actual vs predicted for the first 5 emails
comparison = pd.DataFrame({
    "Actual Label": y_test.iloc[:5].values,
    "Predicted Label": y_pred[:5]
})
print("\nActual vs Predicted (first 5 test emails):")
print(comparison)


# Step 11: Model Evaluation
# Calculate and print accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")


# Step 12: Testing With Custom Messages (Interactive)
def check_email(email_text):
    # Convert email to lowercase and numbers
    text_numbers = vectorizer.transform([email_text.lower()])
    prediction = model.predict(text_numbers)[0]

    if prediction == "spam":
        return "Spam"
    else:
        return "Not Spam (Legitimate)"


print("\n--- Testing Custom Messages ---")
print("Type an email or SMS message to check if it is Spam or Not Spam.")
print("Type 'exit' to quit.\n")

while True:
    user_message = input("Enter a message: ")

    if user_message.strip().lower() in ("exit", "quit"):
        print("Exiting spam detector. Goodbye!")
        break

    if not user_message.strip():
        print("Please enter a valid message.\n")
        continue

    result = check_email(user_message)
    print("Result:", result)
    print("-" * 60)
