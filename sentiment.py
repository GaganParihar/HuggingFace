from transformers import pipeline

# Load sentiment analysis model
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentences = [
    "I love learning artificial intelligence.",
    "This course is very helpful.",
    "I hate waiting for slow computers.",
    "Agentic AI is interesting."
]

for sentence in sentences:
    result = classifier(sentence)

    print("\nSentence:", sentence)
    print("Prediction:", result[0]["label"])
    print("Confidence:", result[0]["score"])
