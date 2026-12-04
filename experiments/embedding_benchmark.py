
import numpy as np
from fastembed import TextEmbedding

# 1. Benchmark dataset
# Label 1: Safe to reuse the same cached answer
# Label 0: Unsafe to reuse the same cached answer

test_pairs = [
    (
        "What is semantic caching?",
        "Explain semantic caching to me.",
        1,
    ),
    (
        "How does an embedding model work?",
        "Explain how text embeddings work.",
        1,
    ),
    (
        "What is the capital of Algeria?",
        "What is the population of Algeria?",
        0,
    ),
    (
        "How do I cancel my subscription?",
        "How do I renew my subscription?",
        0,
    ),
    (
        "Is Algeria located in Africa?",
        "Is Algeria located in Europe?",
        0,
    ),
    (
        "How can I reset my password?",
        "What is the process to reset my password?",
        1,
    ),
    (
        "What is machine learning?",
        "What is deep learning?",
        0,
    ),
    (
        "How much does this product cost?",
        "What is the price of this product?",
        1,
    ),
    # Safe paraphrases
    (
        "What is machine learning?",
        "Can you explain machine learning?",
        1,
    ),
    (
        "How does HTTP work?",
        "Explain how the HTTP protocol works.",
        1,
    ),
    (
        "What is the purpose of Docker?",
        "Why do developers use Docker?",
        1,
    ),
    (
        "How do I install Python?",
        "What are the steps to install Python?",
        1,
    ),

    # Different entities
    (
        "What is the price of an iPhone 16?",
        "What is the price of a Samsung S25?",
        0,
    ),
    (
        "Who is the president of Algeria?",
        "Who is the president of France?",
        0,
    ),

    # Different intentions
    (
        "How do I delete my account?",
        "How do I create an account?",
        0,
    ),
    (
        "How can I increase my subscription?",
        "How can I decrease my subscription?",
        0,
    ),

    # Numerical differences
    (
        "What is 10 multiplied by 5?",
        "What is 10 multiplied by 6?",
        0,
    ),
    (
        "Convert 100 USD to EUR.",
        "Convert 1000 USD to EUR.",
        0,
    ),

    # Different technical concepts
    (
        "What is supervised learning?",
        "What is unsupervised learning?",
        0,
    ),
    (
        "What is a database index?",
        "What is a database transaction?",
        0,
    ),
]


# 2. Initialize embedding model
model = TextEmbedding(
    model_name="BAAI/bge-large-en-v1.5"
)


# 3. Generate embeddings
all_texts = [
    text
    for query_a, query_b, _ in test_pairs
    for text in (query_a, query_b)
]

embeddings = np.array(list(model.embed(all_texts)))


# 4. Calculate cosine similarity
norms = np.linalg.norm(embeddings, axis=1)

similarities = []

for i, (_, _, label) in enumerate(test_pairs):
    vector_a = embeddings[2 * i]
    vector_b = embeddings[2 * i + 1]

    similarity = np.dot(vector_a, vector_b) / (
        norms[2 * i] * norms[2 * i + 1]
    )

    similarities.append((similarity, label))


# 5. Evaluate thresholds
thresholds = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95]



print("\nTHRESHOLD EVALUATION")
print("=" * 85)

print(
    f"{'Threshold':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
    f"{'FP':<8}"
    f"{'FN':<8}"
)

for threshold in thresholds:
    tp = fp = tn = fn = 0

    false_positives = []
    false_negatives = []

    for i, (query_a, query_b, actual) in enumerate(test_pairs):
        similarity, _ = similarities[i]
        predicted = int(similarity >= threshold)

        if predicted == 1 and actual == 1:
            tp += 1
        elif predicted == 1 and actual == 0:
            fp += 1
            false_positives.append(
                (query_a, query_b, similarity)
            )
        elif predicted == 0 and actual == 0:
            tn += 1
        else:
            fn += 1
            false_negatives.append(
                (query_a, query_b, similarity)
            )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    print(
        f"{threshold:<12.2f}"
        f"{precision:<12.3f}"
        f"{recall:<12.3f}"
        f"{f1:<12.3f}"
        f"{fp:<8}"
        f"{fn:<8}"
    )

    if threshold in [0.85, 0.90, 0.92]:
        print(f"\n--- Errors at threshold {threshold} ---")

        for a, b, score in false_positives:
            print(f"FALSE POSITIVE ({score:.4f})")
            print(f"  A: {a}")
            print(f"  B: {b}")

        for a, b, score in false_negatives:
            print(f"FALSE NEGATIVE ({score:.4f})")
            print(f"  A: {a}")
            print(f"  B: {b}")

        print()
