import streamlit as st
import os
import sys
import logging
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


try:
    from src.drive_loader import download_folder_contents
    from src.processor import process_files
    from src.vector_store import add_documents_to_store, get_indexed_files
    from src.agent import ask_question
    from langchain_core.messages import HumanMessage, AIMessage
    import shutil
except Exception as e:
    logger.error(f"Failed to import internal modules: {e}", exc_info=True)
    raise

# Load environment variables
load_dotenv()

st.set_page_config(page_title="Chatbot", page_icon="", layout="wide")

st.title("Chatbot")

# --- Sidebar configuration area ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Prompt user for folder ID or use the one from .env
    env_folder_id = os.environ.get("GOOGLE_DRIVE_FOLDER_ID", "")
    folder_id = st.text_input("Google Drive Folder ID", value=env_folder_id)
    
    st.divider()
    st.subheader("Data Synchronization")
    st.markdown("Sync files from your Google Drive folder into the RAG system.")
    
    if st.button("🔄 Sync Documents", type="primary"):
        if not folder_id:
            st.error("Please provide a Google Drive Folder ID.")
        else:
            try:
                with st.spinner("Checking existing files in database..."):
                    existing_files = get_indexed_files()
                    if existing_files:
                        st.info(f"Found {len(existing_files)} files already in database.")
                
                with st.spinner("Downloading new files from Google Drive..."):
                    downloaded_files = download_folder_contents(folder_id, existing_files=existing_files)
                
                if not downloaded_files:
                    st.warning("No new supported files to download.")
                else:
                    st.success(f"Downloaded {len(downloaded_files)} new files. Processing...")
                    
                    with st.spinner("Processing documents into text chunks..."):
                        chunks = process_files(downloaded_files)
                    
                    if chunks:
                        with st.spinner("Saving embeddings to Qdrant vector database..."):
                            add_documents_to_store(chunks)
                        st.success(f"Successfully synchronized {len(chunks)} chunks into the database!")
                    else:
                        st.warning("No chunks were generated from the downloaded files.")
                
                # Cleanup downloaded files
                if os.path.exists("downloads"):
                    shutil.rmtree("downloads")
                    st.info("🧹 Cleaned up local downloads folder.")
            except Exception as e:
                st.error(f"An error occurred during synchronization: {e}")


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []   # for display
if "lc_history" not in st.session_state:
    st.session_state.lc_history = [] # typed LangChain messages for agent

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "tokens" in message:
            st.caption(message["tokens"])

# React to user input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to display history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Add to typed LangChain history
    st.session_state.lc_history.append(HumanMessage(content=prompt))

    # Assistant response Generation
    with st.chat_message("assistant"):
        try:
            # Query the agent with full chat history (excluding last human msg already passed as input)
            history_for_agent = st.session_state.lc_history[:-1]
            
            # Show a live thinking panel
            with st.status("Thinking...", expanded=True) as thinking_status:
                st.write("**Step 1:** Understanding your question...")
                response_data = ask_question(prompt, chat_history=history_for_agent)
                
                # Show each search step the agent took
                thinking_steps = response_data.get("thinking_steps", [])
                if thinking_steps:
                    for i_step, step in enumerate(thinking_steps, 1):
                        tool_display = "Internal Document Search" if step['tool'] == "search_documents" else "External Document Search (SerpAPI)"
                        st.write(f"**Step {i_step+1} – {tool_display}:** `{step['query']}`")
                        with st.expander(f"{tool_display} results (attempt {i_step})"):
                            st.markdown(f"**Tool Output:**\n{step['result']}")
                    st.write(f"**Step {len(thinking_steps)+2} – Self-critique:** Comparing results and reviewing quality...")
                else:
                    st.write("**Step 2:** Found answer in conversation history — no search needed.")
                
                thinking_status.update(label="Done thinking", state="complete", expanded=False)
            
            answer = response_data["answer"]
            input_tokens = response_data["input_tokens"]
            output_tokens = response_data["output_tokens"]
            total_tokens = response_data["total_tokens"]
            
            # Display the answer
            st.markdown(answer)
            
            # Display token/call usage
            token_msg = (
                f"**Token Usage:** {input_tokens} Input + {output_tokens} Output = {total_tokens} Total"
                f"  |  **Searches:** {len(thinking_steps)}"
            )
            st.caption(token_msg)
            
            # Add assistant response to display history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer,
                "tokens": token_msg
            })
            # Add to typed LangChain history for future turns
            st.session_state.lc_history.append(AIMessage(content=answer))
            
        except Exception as e:
            st.error(f"Error generating response: {e}. Please ensure the GOOGLE_API_KEY is set correctly.")
