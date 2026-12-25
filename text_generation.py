from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="openai-community/gpt2"
)

prompt = "Artificial Intelligence will transform"

result = generator(
    prompt,
    max_new_tokens=60,
    do_sample=True,
    temperature=0.7,
    top_k=50
)

print(result[0]["generated_text"])