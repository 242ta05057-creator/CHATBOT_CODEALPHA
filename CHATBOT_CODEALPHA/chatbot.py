from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# FAQ questions
questions = [
    "What is Artificial Intelligence?",
    "What is Machine Learning?",
    "What is Python?",
    "What is Deep Learning?",
    "What is a chatbot?"
]

# Answers
answers = [
    "AI is the simulation of human intelligence by machines.",
    "Machine Learning is a subset of AI.",
    "Python is a programming language.",
    "Deep Learning is a part of Machine Learning.",
    "A chatbot is a program that communicates with users."
]

# Create TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)


# Chatbot function
def chatbot(user_question):

    user_vec = vectorizer.transform([user_question])

    similarity = cosine_similarity(user_vec, X)

    index = np.argmax(similarity)

    if similarity[0][index] < 0.25:
        return "Sorry, I don't understand."

    return answers[index]


# Chat loop
print("FAQ Chatbot")
print("Type 'exit' to stop")
while True:
    user_question = input("\nYou: ")

    if user_question.lower() == "exit":
        print("Bot: Thank you! Goodbye.")
        break

    response = chatbot(user_question)

    print("Bot:", response)

