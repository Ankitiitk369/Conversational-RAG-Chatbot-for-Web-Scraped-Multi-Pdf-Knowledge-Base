from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from prompts import qa_system_prompt, contextualize_q_system_prompt
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain, RetrievalQA
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv
import os

load_dotenv()

from flask import Flask, render_template, request

chat_history = []
conversation_store = {}
FAISS_PATH = "faiss_fastembed"

app = Flask(__name__)

def get_llm():
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_api_key and groq_api_key.startswith("gsk_"):
        os.environ["GROQ_API_KEY"] = groq_api_key
        print(f"Using Groq LLM ({groq_api_key[:8]}...)")
        return ChatGroq(model_name="llama-3.1-8b-instant", api_key=groq_api_key)
    
    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_api_key and openai_api_key.startswith("sk-proj-"):
        os.environ["OPENAI_API_KEY"] = openai_api_key
        print(f"Using OpenAI API ({openai_api_key[:8]}...)")
        return ChatOpenAI(model="gpt-3.5-turbo", api_key=openai_api_key)
    
    print("Defaulting to Groq LLM")
    os.environ["GROQ_API_KEY"] = groq_api_key
    return ChatGroq(model_name="llama-3.1-8b-instant", api_key=groq_api_key)

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in conversation_store:
        print(f"Creating store for session {session_id}")
        conversation_store[session_id] = ChatMessageHistory()

    return conversation_store[session_id]

def get_document_loader():
    loader = DirectoryLoader('static', glob="**/*.pdf", show_progress=True, loader_cls=PyPDFLoader)
    docs = loader.load()
    return docs

def get_text_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

def get_embeddings():
    path = os.path.join(os.getcwd(), FAISS_PATH)
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    if os.path.exists(path):
        print(f"Index exists. Loading from {path}")
        db = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    else:
        print(f"Index does not exist. Creating at {path}.")
        documents = get_document_loader()
        chunks = get_text_chunks(documents)
        db = FAISS.from_documents(chunks, embeddings)
        print(f"Index created. Storing at {path}.")
        db.save_local(path)
    
    return db

def get_retriever():
    db = get_embeddings()
    retriever = db.as_retriever()
    return retriever

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/chat', methods=['GET', 'POST'])
def document_display():
    if request.method == 'GET':
        return render_template('chat.html')
    
    question = request.form['question']
    llm = get_llm()
    retriever = get_retriever()

    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )
    
    try:
        response = conversational_rag_chain.invoke(
            {"input": question},
            config={"configurable": {"session_id": "abc123"}},
        )
        chat_history.append(question)
        chat_history.append(response['answer'])
    except Exception as e:
        import traceback
        print("EXCEPT:", e)
        traceback.print_exc()
        chat_history.append(question)
        chat_history.append(f"Error: {str(e)}")
    
    return render_template('chat.html', chat_history=chat_history)

@app.route('/clear', methods=['GET', 'POST'])
def clear_history():
    global chat_history, conversation_store
    chat_history = []
    conversation_store = {}
    return render_template('chat.html', chat_history=chat_history)

if __name__ == "__main__":
    app.run(debug=True)