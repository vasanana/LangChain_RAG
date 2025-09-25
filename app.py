from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from transformers import pipeline

documents = [
    "LangChain is a framework for developing applications powered by language models.",
    "RAG stands for Retrieval-Augmented Generation, which improves LLMs with external knowledge.",
    "FastAPI is a modern web framework for building APIs with Python.",
    "Python is a popular programming language used for web development, data science, and automation.",
    "AI stands for Artificial Intelligence, which enables machines to perform tasks that usually require human intelligence.",
    "Transformers are a type of neural network architecture widely used in NLP tasks, such as text generation and classification."
]

text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=0)
docs = text_splitter.create_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma.from_documents(docs, embeddings)
retriever = db.as_retriever(search_kwargs={"k": 2})

#load model
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=100
)
llm = HuggingFacePipeline(pipeline=generator)

template = """Answer the following question in 1-2 concise sentences.
Use context if relevant: {context}

Question: {question}
Answer:"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=template
)

qa_chain = LLMChain(llm=llm, prompt=prompt)

app = FastAPI()

class QueryRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(req: QueryRequest):
    retrieved_docs = retriever.get_relevant_documents(req.question)
    context = " ".join([doc.page_content for doc in retrieved_docs])

    answer = qa_chain.run({"context": context, "question": req.question})

    return {
        "answer": answer.strip(),
        "sources": [doc.page_content for doc in retrieved_docs]
    }
