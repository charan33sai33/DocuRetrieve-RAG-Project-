import os
import csv
import chromadb
from sentence_transformers import SentenceTransformer

# 1. PROJECT CONFIGURATION

folder = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(folder, "chroma_db")
COLLECTION_NAME = "zepto_policies"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3

# 2. TEST DATASET
test_cases = [
    {"query": "Can I combine a gift voucher with another way of paying?",
     "expected_document": "doc_07"},

    {"query": "What should I do if my delivery is running late and the rider has not moved?",
     "expected_document": "doc_04"},

    {"query": "Can I return a personal care item after opening its packaging?",
     "expected_document": "doc_02"},

    {"query": "At what point does cancelling an order stop being free?",
     "expected_document": "doc_05"},

    {"query": "What advantages do customers receive with Zepto Pass?",
     "expected_document": "doc_03"},

    {"query": "How should I report groceries that arrived damaged?",
     "expected_document": "doc_06"},

    {"query": "What is the usual delivery time for an order?",
     "expected_document": "doc_01"},

    {"query": "Can I contact customer support late at night?",
     "expected_document": "doc_08"},

    {"query": "How long can I use a Zepto gift card after buying it?",
     "expected_document": "doc_07"},

    {"query": "Will I get my membership fee back if I cancel my pass?",
     "expected_document": "doc_03"},

    {"query": "Where can I follow my delivery person's live location?",
     "expected_document": "doc_04"},

    {"query": "How long do I have to report spoiled items?",
     "expected_document": "doc_02"},

    {"query": "What happens if no delivery rider is available for a packed order?",
     "expected_document": "doc_05"},

    {"query": "Does Zepto offer phone support or email assistance?",
     "expected_document": "doc_08"},

    {"query": "What is the minimum cart value for free delivery?",
     "expected_document": "doc_01"},

    {"query": "What proof should I provide for an expensive missing-item complaint?",
     "expected_document": "doc_06"},

    {"query": "How much does the premium Zepto membership cost each month?",
     "expected_document": "doc_03"},

    {"query": "Can I cancel an order in the app once packing has started?",
     "expected_document": "doc_05"},

    {"query": "How quickly should a refund appear on my original payment method?",
     "expected_document": "doc_02"},

    {"query": "Are gift cards available in different monetary values?",
     "expected_document": "doc_07"},

    {"query": "When can I start tracking the rider assigned to my order?",
     "expected_document": "doc_04"},

    {"query": "What should I do when an item is missing from my delivered order?",
     "expected_document": "doc_06"},

    {"query": "Is there an additional charge for faster delivery?",
     "expected_document": "doc_01"},

    {"query": "How soon does the email support team respond?",
     "expected_document": "doc_08"},

    {"query": "Are unopened non-perishable products eligible for returns?",
     "expected_document": "doc_02"}
]
# 3. INITIALIZE EMBEDDING MODEL
print("\nLoading Sentence Transformer...")
embedder = SentenceTransformer(MODEL_NAME)

# 4. CONNECT TO EXISTING CHROMADB

print("Connecting to ChromaDB...")

if not os.path.isdir(db_path):
    raise FileNotFoundError(
        "ChromaDB directory not found. "
        "Run support_assistant.py first."
    )

client = chromadb.PersistentClient(
    path=db_path
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

document_count = collection.count()

if document_count == 0:
    raise RuntimeError(
        "No documents found in ChromaDB."
    )

print("Documents available:", document_count)

# 5. RETRIEVAL EVALUATION

results = []

top1_correct = 0
top3_correct = 0

print("\nStarting Retrieval Evaluation...\n")


for index, test in enumerate(test_cases, start=1):

    query = test["query"]

    expected_document = test["expected_document"]

    # Generate query embedding

    query_embedding = embedder.encode(
        [query]
    ).tolist()


    # Retrieve top 3 matching documents

    result = collection.query(

        query_embeddings=query_embedding,

        n_results=min(TOP_K, document_count),

        include=["distances"]
    )


    retrieved_ids = result["ids"][0]

    distances = result["distances"][0]


    # Check expected document rank

    if expected_document in retrieved_ids:

        rank = retrieved_ids.index(
            expected_document
        ) + 1

    else:

        rank = None


    # Calculate Top-1 and Top-3 correctness

    top1 = (
        len(retrieved_ids) > 0
        and retrieved_ids[0] == expected_document
    )

    top3 = expected_document in retrieved_ids


    if top1:
        top1_correct += 1

    if top3:
        top3_correct += 1

    # Store evaluation result

    results.append({

        "Query": query,

        "Expected Document": expected_document,

        "Retrieved Documents": ", ".join(retrieved_ids),

        "Expected Document Rank": rank if rank else "Not Found",

        "Top-1 Correct": top1,

        "Top-3 Correct": top3,

        "Top-1 Distance": (
            distances[0] if distances else ""
        )

    })

    # Display individual result

    print(f"Test Case {index}")

    print("Query:", query)

    print("Expected:", expected_document)

    print("Retrieved:", retrieved_ids)

    print("Rank:", rank if rank else "Not Found")

    print("Top-1:", top1)

    print("Top-3:", top3)

    print("-" * 55)

# 6. CALCULATE ACCURACY

total_queries = len(test_cases)

top1_accuracy = (
    top1_correct / total_queries
) * 100

top3_accuracy = (
    top3_correct / total_queries
) * 100

# 7. DISPLAY FINAL RESULTS

print("\n======================================")

print("       RETRIEVAL EVALUATION")

print("======================================")

print("Total Queries:", total_queries)
print(
    f"Top-1 Accuracy: {top1_accuracy:.2f}%"
)
print(
    f"Top-3 Accuracy: {top3_accuracy:.2f}%"
)
print("======================================")


# 8. SAVE RESULTS TO CSV

output_path = os.path.join(
    folder,
    "retrieval_results.csv"
)

with open(
    output_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    fieldnames = results[0].keys()

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(results)


print("\nResults saved to:", output_path)