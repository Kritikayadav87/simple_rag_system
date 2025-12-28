import os
import uuid
import chromadb
from datetime import datetime
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from openai import OpenAI
from chromadb.utils import embedding_functions

# 1. SETUP & CONFIGURATION
load_dotenv()
api_key = os.getenv("GITHUB_TOKEN")

client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=api_key
)

# Initialize local ChromaDB 
db_path = "./chroma_db"
db_client = chromadb.PersistentClient(path=db_path)
sentence_transformer = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = db_client.get_or_create_collection(name="documents_collection", embedding_function=sentence_transformer)

conversation = {}

# 2. DOCUMENT EXTRACTION
def extract_text(file_path: str):
    text = ""
    try:
        with open(file_path, 'rb') as file:
            pdf_reader = PdfReader(file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def read_document(file_path: str):
    _, file_extension = os.path.splitext(file_path)
    if file_extension.lower() == ".pdf":
        return extract_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")

# 3.CHUNKING
def split_text(text: str, chunk_size: int = 500, overlap: int = 100):
    text = text.replace('\n', ' ')
    sentences = text.split('.')
    chunks = []
    current_chunk = []
    current_size = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence: continue
        sentence += '.'
        sentence_size = len(sentence)
        
        if current_size + sentence_size > chunk_size and current_chunk:
            combined_text = ' '.join(current_chunk)
            chunks.append(combined_text)
            
            
            overlap_text = ""
            new_current_chunk = []
            for prev_sent in reversed(current_chunk):
                if len(prev_sent) + len(overlap_text) <= overlap:
                    new_current_chunk.insert(0, prev_sent)
                    overlap_text = prev_sent + " " + overlap_text
                else:
                    break
            current_chunk = new_current_chunk + [sentence]
            current_size = len(' '.join(current_chunk))
        else:
            current_chunk.append(sentence)
            current_size += sentence_size
            
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    return chunks

# 4. DATABASE INGESTION 
def process_document(file_path: str):
    content = read_document(file_path)
    if not content: return [], [], []
    chunks = split_text(content)
    file_name = os.path.basename(file_path)
    metadatas = [{"source": file_name, "chunk": i} for i in range(len(chunks))]
    ids = [f"{file_name}_chunk_{i}" for i in range(len(chunks))]
    return ids, chunks, metadatas

def add_to_collection(collection, ids, texts, metadatas):
    if not texts: return
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        end_idx = min(i + batch_size, len(texts))
        collection.add(
            documents=texts[i:end_idx],
            metadatas=metadatas[i:end_idx],
            ids=ids[i:end_idx]
        )

# 5. RAG LOGIC
def semantic_search(collection, query: str, n_results: int = 3):
    return collection.query(query_texts=[query], n_results=n_results)

def get_context_with_sources(results):
    context = "\n\n".join(results['documents'][0])
    sources = [f"{meta['source']}(chunk {meta['chunk']})" for meta in results['metadatas'][0]]
    return context, sources

def contextualize_query(query: str, conversation_history: str, client):
    system_prompt = "Given chat history and a new question, reformulate it into a standalone question. Do NOT answer it."
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"History: {conversation_history}\nQuery: {query}"}
        ],
        temperature=0
    )
    return completion.choices[0].message.content

def generate_response(query: str, context: str, conversation_history: str):
    system_prompt = "You are a concise office assistant. Use ONLY the provided context to answer. No fluff."
    user_content = f"Context: {context}\nHistory: {conversation_history}\nQuestion: {query}"
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        temperature=0
    )
    return response.choices[0].message.content

# 6. SESSION MANAGEMENT
def create_session():
    session_id = str(uuid.uuid4())
    conversation[session_id] = []
    return session_id

def add_message(session_id, role, content):
    conversation[session_id].append({"role": role, "content": content, "timestamp": datetime.now().isoformat()})

def format_history_for_prompt(session_id):
    history = conversation.get(session_id, [])
    formatted = ""
    for msg in history[-5:]: 
        role = "human" if msg["role"] == "user" else "assistant"
        formatted += f"[{role}]: {msg['content']}\n"
    return formatted

def conversational_rag_query(collection, query, session_id):
    history = format_history_for_prompt(session_id)
    standalone_query = contextualize_query(query, history, client)
    
    search_results = semantic_search(collection, standalone_query)
    context, sources = get_context_with_sources(search_results)
    
    answer = generate_response(standalone_query, context, history)
    add_message(session_id, "user", query)
    add_message(session_id, "assistant", answer)
    return answer, sources

# 7. MAIN EXECUTION
if __name__ == "__main__":
    if collection.count() == 0:
        file_path = r"C:\Users\Kritika\OneDrive\Desktop\RAG\data\manual.pdf"
        if os.path.exists(file_path):
            print("Ingesting document...")
            ids, texts, metas = process_document(file_path)
            add_to_collection(collection, ids, texts, metas)
        else:
            print(f"File not found: {file_path}")
    else:
        print(f"Database ready with {collection.count()} chunks.")

    # Start Chat
    session_id = create_session()
    print("\nSystem Online. Type 'exit' to quit.")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['exit', 'quit']: break
        
        answer, sources = conversational_rag_query(collection, user_input, session_id)
        print(f"\nAssistant: {answer}")
        print(f"(Sources: {', '.join(sources)})\n" + "-"*30)