import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


df = pd.read_csv("final_spam_dataset.csv")

print("Dataset loaded successfully.")
print("Total rows and columns:", df.shape)


print("\nFirst 5 emails:")
print(df.head())

print("\nLast 5 emails:")
print(df.tail())

print("\nColumn names:", list(df.columns))
print("\nDataset information:")
df.info()


print("\nMissing values in each column:")
print(df.isnull().sum())

df = df.dropna()

print("\nTotal messages per category:")
print(df["label"].value_counts())


df["text"] = df["text"].str.lower()

print("\nSample email text after lowercase:")
print(df["text"].iloc[0][:150])


X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20)

print("\nNumber of training emails:", len(X_train))
print("Number of testing emails: ", len(X_test))


vectorizer = CountVectorizer(stop_words="english")

X_train_numbers = vectorizer.fit_transform(X_train)
X_test_numbers = vectorizer.transform(X_test)

print("\nText successfully converted to numbers.")
print("Training data shape:", X_train_numbers.shape)


model = MultinomialNB()
model.fit(X_train_numbers, y_train)

print("\nModel training completed successfully.")


y_pred = model.predict(X_test_numbers)

comparison = pd.DataFrame({
    "Actual Label": y_test.iloc[:5].values,
    "Predicted Label": y_pred[:5]
})
print("\nActual vs Predicted (first 5 test emails):")
print(comparison)


accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")


def check_email(email_text):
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
