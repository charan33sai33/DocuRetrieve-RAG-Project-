# DocuRetrieve – Local LLM Based RAG Customer Support Assistant

## 1. Project Overview

DocuRetrieve is a Retrieval-Augmented Generation (RAG) based customer support assistant designed to answer user queries related to Zepto policies.

The system retrieves relevant information from a collection of policy documents using semantic search and generates context-aware answers using a locally running Large Language Model (LLM).

Unlike cloud-based AI applications, DocuRetrieve uses **Ollama with Llama 3.2**, allowing the language model to run locally on the user's computer without depending on external LLM APIs.

The project combines Natural Language Processing (NLP), semantic search, vector embeddings, vector database storage, and Large Language Models to provide relevant and context-based responses.

## 2. Key Features

- **Retrieval-Augmented Generation (RAG):** Combines document retrieval with LLM-based answer generation.
- **Local LLM Integration:** Uses Ollama with Llama 3.2 running locally.
- **Semantic Search:** Retrieves relevant documents based on the meaning of user queries.
- **Text Embeddings:** Uses Sentence Transformers (`all-MiniLM-L6-v2`) to convert text into numerical vector representations.
- **Vector Database:** Uses ChromaDB to store and retrieve document embeddings.
- **Intent Classification:** Identifies whether a query is related to Zepto policies or is a general question.
- **LangGraph Workflow:** Manages the application flow through different processing nodes.
- **Source Identification:** Displays the document IDs used to generate an answer.
- **Confidence Score:** Provides a confidence value with the generated response.
- **Retrieval Evaluation:** Evaluates document retrieval using Top-1 and Top-3 accuracy.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NLP | Understanding and processing text queries |
| Sentence Transformers | Generating text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Vector database |
| Ollama | Running the local LLM |
| Llama 3.2 | Local language model |
| LangGraph | Managing the RAG workflow |
| Pydantic | Structured response validation |
| CSV | Storing retrieval evaluation results |

## 4. Project Architecture

The project follows a Retrieval-Augmented Generation architecture.

### Workflow

1. **Document Loading:** The system reads eight Zepto policy documents from the `docs` directory.
2. **Text Embedding:** Sentence Transformers converts the documents into numerical embeddings.
3. **Vector Storage:** The embeddings and corresponding documents are stored in ChromaDB.
4. **User Query:** The user enters a question through the terminal interface.
5. **Intent Classification:** LangGraph identifies whether the query is a policy-related question or a general question.
6. **Semantic Retrieval:** For policy questions, the system converts the query into an embedding and searches ChromaDB for the three most relevant documents.
7. **Context Generation:** The retrieved documents are combined to form the context for the LLM.
8. **Answer Generation:** Ollama runs Llama 3.2 locally to generate an answer using the retrieved context.
9. **Response Display:** The system displays the generated answer, source document IDs, and confidence score.

### Architecture Flow

```text
        Zepto Policy Documents
                  |
                  v
          Document Loading
                  |
                  v
        Sentence Transformer
          (Text Embeddings)
                  |
                  v
              ChromaDB
           (Vector Storage)
                  |
                  v
             User Query
                  |
                  v
         Intent Classification
              (LangGraph)
                  |
          +-------+-------+
          |               |
          v               v
    Policy Question   General Question
          |               |
          v               v
    Query Embedding   Direct Answer
          |
          v
    Semantic Search
       (Top 3)
          |
          v
    Retrieved Context
          |
          v
      Ollama LLM
      (Llama 3.2)
          |
          v
    Generated Answer
          |
          v
    Answer + Sources
      + Confidence
```

## 5. Project Structure

```text
DocuRetrieve-RAG-Project/
│
├── docs/
│   ├── doc_01.txt
│   ├── doc_02.txt
│   ├── doc_03.txt
│   ├── doc_04.txt
│   ├── doc_05.txt
│   ├── doc_06.txt
│   ├── doc_07.txt
│   └── doc_08.txt
│
├── support_assistant.py
├── evaluate_retrieval.py
├── requirements.txt
├── retrieval_results.csv
├── Dockerfile
├── .gitignore
└── README.md
```

### Main Files

- `support_assistant.py`: Implements the complete RAG application, local LLM integration, intent classification, document retrieval, and terminal interface.
- `evaluate_retrieval.py`: Evaluates the semantic retrieval performance using predefined test queries.
- `docs/`: Contains the eight Zepto policy documents.
- `chroma_db/`: Local persistent vector database generated by the application.
- `retrieval_results.csv`: Stores individual retrieval evaluation results.

## 6. Installation and Setup

### Prerequisites

Install the following before running the project:

- Python 3.10 or a compatible supported Python version.
- Ollama.
- Llama 3.2 local model.
- Git.

### Step 1: Clone the Repository

```bash
git clone https://github.com/charan33sai33/DocuRetrieve-RAG-Project-.git
```

### Step 2: Navigate to the Project Directory

```bash
cd DocuRetrieve-RAG-Project-
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Install Ollama

Download and install Ollama:

https://ollama.com/download

### Step 7: Download the Local LLM

Open the terminal and execute:

```bash
ollama pull llama3.2
```

This downloads the Llama 3.2 model to your local computer.

Check the installed models:

```bash
ollama list
```

## 7. Running the Project

Make sure Ollama is running and the Llama 3.2 model is installed.

From the project directory, execute:

```bash
python support_assistant.py
```

The application starts an interactive terminal interface.

Example:

```text
======================================
 DOCURETRIEVE - LOCAL RAG
======================================

Local LLM Model: llama3.2
Documents in ChromaDB: 8

Local LLM mode is enabled.

Ask questions about Zepto policies.
Type 'exit' or 'quit' to close the application.

You:
```

Enter your questions about Zepto policies.

To close the application:

```text
exit
```

## 8. Example Application Usage

### Example 1: Policy-Related Question

**User Query:**

```text
What is the delivery fee?
```

**Expected Processing:**

1. The query is classified as a policy question.
2. The query is converted into an embedding.
3. ChromaDB retrieves the three most relevant policy documents.
4. The retrieved context is passed to Llama 3.2.
5. The LLM generates a response based on the retrieved context.

The application displays:

- Generated answer.
- Retrieved source document IDs.
- Confidence score.

*The actual answer depends on the content of the policy documents and the model response.*

### Example 2: General Question

**User Query:**

```text
What is the capital of India?
```

The query is classified as a general question and follows the direct-answer branch instead of policy-document retrieval.

The assistant is instructed to restrict its responses to Zepto policy-related information.

## 9. Retrieval Evaluation

The project includes a separate evaluation program named `evaluate_retrieval.py`.

It evaluates how effectively the semantic search system retrieves the expected policy documents for predefined user queries.

The current evaluation dataset contains **24 test questions** distributed across eight Zepto policy documents in mixed order.

### Evaluation Methodology

1. Load the predefined test questions.
2. Generate embeddings for each query using `all-MiniLM-L6-v2`.
3. Retrieve the top three matching documents from ChromaDB.
4. Compare the retrieved document IDs with the expected document IDs.
5. Calculate Top-1 and Top-3 accuracy.
6. Store individual evaluation results in a CSV file.

### Evaluation Metrics

**Top-1 Accuracy**

Measures the percentage of queries for which the expected document is ranked first.

Formula:

```text
Top-1 Accuracy =
(Correct Top-1 Predictions / Total Queries) × 100
```

**Top-3 Accuracy**

Measures the percentage of queries for which the expected document appears within the first three retrieved results.

Formula:

```text
Top-3 Accuracy =
(Queries with Expected Document in Top 3
 / Total Queries) × 100
```

### Run the Evaluation

First ensure that the application has initialized the ChromaDB collection.

Then execute:

```bash
python evaluate_retrieval.py
```

### Evaluation Output

The evaluation script generates:

- `retrieval_results.csv`: Individual query results, expected documents, retrieved documents, document ranks, and correctness indicators.

The terminal displays the overall Top-1 and Top-3 accuracy.

**Note:** Evaluation percentages should be updated using the actual output generated by running the evaluation script. Retrieval accuracy is different from the factual accuracy of LLM-generated answers.

## 10. Advantages

- Runs the LLM locally without depending on external LLM APIs.
- Reduces the need to send policy queries and retrieved context to an external LLM service.
- Retrieves information using semantic similarity rather than relying only on exact keyword matching.
- Generates context-aware responses using retrieved policy documents.
- Provides source document identification.
- Uses a modular workflow through LangGraph.
- Supports systematic retrieval evaluation.

## 11. Limitations

- Answer quality depends on the quality and completeness of the policy documents.
- Local LLM performance depends on available system memory and hardware.
- Semantic retrieval may occasionally return less relevant documents.
- The system is currently designed specifically for Zepto policy-related queries.
- The evaluation dataset is limited to a predefined set of test questions.
- Generated answers may still contain inaccuracies and should be checked against the original documents.

## 12. Future Enhancements

- Add more policy documents and expand the knowledge base.
- Increase the retrieval evaluation dataset.
- Improve retrieval using document chunking and reranking.
- Develop a graphical user interface.
- Add support for PDF and DOCX document uploads.
- Experiment with different embedding models.
- Compare different locally running LLMs.
- Improve answer evaluation using additional metrics.

## 13. Conclusion

DocuRetrieve demonstrates the implementation of a local Retrieval-Augmented Generation system for policy-based customer support.

By combining Sentence Transformers, ChromaDB, LangGraph, Ollama, and Llama 3.2, the system retrieves relevant policy information and generates context-aware answers without relying on an external LLM API.

The project also includes a separate retrieval evaluation module that measures document retrieval performance using Top-1 and Top-3 accuracy.

Overall, the project demonstrates practical applications of Natural Language Processing, semantic search, vector databases, and locally deployed Large Language Models.