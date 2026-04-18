import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

'''***Pre-requisites for running this project***
1. Make sure you have Ollama installed on your device.
2. Make sure to pull the llama3 model from ollama.
3. Make sure to setup a virtual environment and install all the deps from requirements.txt file.
'''


# Load LLM
llm = OllamaLLM(model='llama3')

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
    You are an intelligent assistant.

    Use the following context to answer the question clearly and concisely.
    If the answer is not in the context, say "Not found in document".

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)

# Streamlit UI
st.title("📄 Document Q&A System")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # Load document
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split text
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    texts = splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings()

    # Vector DB
    db = FAISS.from_documents(texts, embeddings)

    # Retriever + QA
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k":3}),
        chain_type_kwargs={"prompt": prompt}
    )

    # Ask question
    query = st.text_input("Ask a question")

    if query:
        answer = qa.invoke({"query": query})
        st.write("### Answer:")
        st.write(answer["result"])