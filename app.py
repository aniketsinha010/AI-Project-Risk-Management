import streamlit as st
import os
import tempfile
from rag_pipeline import create_rag_pipeline

st.set_page_config(page_title="Risk Management AI", layout="wide")

st.title("AI Project Risk Management System")
st.write("Powered by a 2-Agent LLM Architecture")

# Initialize session state so the database isn't rebuilt on every keystroke
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# Sidebar for file upload
with st.sidebar:
    st.header("1. Data Source")
    uploaded_file = st.file_uploader("Upload project report (.txt)", type=["txt"])

# Process the file if it's uploaded and the chain hasn't been built yet
if uploaded_file is not None and st.session_state.qa_chain is None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_file_path = temp_file.name

    with st.spinner("Initializing Vector Store and AI Agents..."):
        try:
            st.session_state.qa_chain = create_rag_pipeline(temp_file_path)
            st.success("System Ready!")
        except Exception as e:
            st.error(f"Error processing document: {e}")
        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)

# Main UI for the Bot
if st.session_state.qa_chain is not None:
    st.header("2. Risk Analysis Bot")
    question = st.text_input("Ask a question about the project's risks (e.g., 'What are the main budget risks and how do we solve them?'):")

    if st.button("Run Multi-Agent Analysis"):
        if question:
            with st.spinner("Agents are analyzing and synthesizing a response..."):
                
                # Invoke the chain (it now cleanly returns a single string)
                result = st.session_state.qa_chain.invoke(question)
                
                # Print the final string directly to the UI
                st.subheader("Final Analysis")
                st.write(result)
                
        else:
            st.warning("Please enter a question to analyze.")
            
elif uploaded_file is None:
    st.info("👈 Please upload a .txt document in the sidebar to begin.")