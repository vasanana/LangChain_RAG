# LangChain RAG Project
This project is a FastAPI-based API that allows users to ask questions about a set of documents. It uses Retrieval-Augmented Generation (RAG) to enhance the answers from a language model (LLM) with external knowledge. The documents are split into smaller chunks, converted into embeddings, and stored in a vector database (Chroma). When a question is asked, the system retrieves the most relevant context from the database and generates a concise answer using the Flan-T5 model.

## Technologies Used
*1. Python, FastAPI*

*2. LangChain (RAG, LLMChain, PromptTemplate)*

*3. HuggingFace Transformers (Flan-T5, sentence-transformers)*  

*4. Chroma (vector store)* 

*5. Pydantic (request validation)*

## Workflow

### 1. Prepare Documents
A set of text documents is collected. Documents are split into smaller chunks using `CharacterTextSplitter`.
### 2. Create Embeddings
Each document chunk is converted into a numeric vector using `HuggingFaceEmbeddings`.
### 3. Store in Vector Database
Embeddings are stored in **Chroma** for similarity-based retrieval.
### 4. Setup Retriever
The retriever fetches the most relevant documents from the database based on user queries.
### 5. Build Language Model (LLM)
Uses `HuggingFacePipeline` with `google/flan-t5-base` to generate answers.
### 6. Create Prompt
- A prompt template provides relevant context to the model.
- Ensures answers are short and concise (1-2 sentences).
### 7. Build FastAPI Endpoint
- `/chat` endpoint accepts a POST request with a question.
- Returns the generated answer along with relevant sources.

## Example Request & Response
### Request (POST/chat)

```http

{
  "question": "What is RAG?"
}
```

### Response
```http

{
  "answer": "RAG (Retrieval-Augmented Generation) enhances language models by leveraging external knowledge.",
  "sources": [
    "RAG stands for Retrieval-Augmented Generation, which improves LLMs with external knowledge."
  ]
}
```
