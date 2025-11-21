import streamlit as st
import os
import tempfile
import shutil

# --- 1. FIX FOR STREAMLIT CLOUD SQLITE ---
# Streamlit Cloud uses an old SQLite version that breaks ChromaDB.
# This forces it to use the newer 'pysqlite3' library.
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

# Now import the rest
from langchain_community.document_loaders import GoogleDriveLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# --- 2. SETUP PAGE & SECRETS ---
st.set_page_config(page_title="Drive Tracker", page_icon="📂")
st.title("📂 Google Drive Tracker")

# Get API Keys from Streamlit Secrets (we will set these up in Phase 3)
if "OPENAI_API_KEY" in st.secrets:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
else:
    st.error("OpenAI API Key missing in secrets.")
    st.stop()

# --- 3. AUTHENTICATION HELPER ---
def get_credentials_file():
    """
    GoogleDriveLoader requires a physical file path for credentials.
    We create a temp file from the secrets JSON content.
    """
    if "GOOGLE_CREDENTIALS" not in st.secrets:
        st.error("Google Credentials missing in secrets.")
        st.stop()
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        f.write(st.secrets["GOOGLE_CREDENTIALS"])
        return f.name

# --- 4. LOGIC (CACHED) ---
@st.cache_resource
def initialize_tracker():
    """
    Scans Google Drive and builds the database. 
    Cached so it doesn't re-run on every button click.
    """
    creds_file_path = get_credentials_file()
    folder_id = st.secrets.get("GOOGLE_FOLDER_ID")
    
    if not folder_id:
        st.error("GOOGLE_FOLDER_ID missing in secrets.")
        return None

    with st.spinner(f"Scanning Google Drive Folder ({folder_id})..."):
        try:
            # Load files
            loader = GoogleDriveLoader(
                folder_id=folder_id,
                credentials_path=creds_file_path,
                recursive=True
            )
            documents = loader.load()
            st.success(f"Found {len(documents)} documents.")
            
            # Split & Embed
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            texts = text_splitter.split_documents(documents)
            
            embedding = OpenAIEmbeddings()
            # We use a volatile (in-memory) DB for Cloud since disk gets wiped anyway on restart
            vectordb = Chroma.from_documents(documents=texts, embedding=embedding)
            
            # Create Chain
            llm = ChatOpenAI(model_name="gpt-4", temperature=0)
            qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectordb.as_retriever())
            
            return qa_chain
            
        except Exception as e:
            st.error(f"Error: {e}")
            return None
        finally:
            # Clean up the sensitive temp file
            if os.path.exists(creds_file_path):
                os.remove(creds_file_path)

# Initialize the chain
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = initialize_tracker()

# --- 5. CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle User Input
if prompt := st.chat_input("Ask about your files..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        if st.session_state.qa_chain:
            response = st.session_state.qa_chain.invoke(prompt)
            result = response['result']
            st.markdown(result)
            st.session_state.messages.append({"role": "assistant", "content": result})
        else:
            st.error("Tracker not initialized.")