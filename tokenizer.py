from transformers import AutoTokenizer

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

text = "I am learning Agentic AI."

# Tokenize text
tokens = tokenizer.tokenize(text)

# Convert tokens into IDs
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print("Original Text:", text)
print("Tokens:", tokens)
print("Token IDs:", token_ids)

# Complete encoding
encoding = tokenizer(
    text,
    padding=True,
    truncation=True,
    return_tensors="pt"
)

print("\nInput IDs:")
print(encoding["input_ids"])

print("\nAttention Mask:")
print(encoding["attention_mask"])