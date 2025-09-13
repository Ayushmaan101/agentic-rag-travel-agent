# app.py (Final Version)

import streamlit as st
from travel_agent import load_agent

# Use st.cache_resource to load the agent only once and prevent reloading
@st.cache_resource
def get_agent():
    """Loads the agent and caches it for the Streamlit session."""
    return load_agent()

# --- Streamlit Page Configuration ---
st.set_page_config(page_title="Rapid AI Travel Agent", layout="wide")
st.title("🌍 Rapid AI Travel Agent")
st.caption("Your personal AI travel assistant, powered by a custom-trained model.")

# --- Load the Agent with a Spinner ---
# The spinner will only show the first time the agent is loaded.
with st.spinner("Loading AI Travel Agent... This may take a minute on first run."):
    agent_executor = get_agent()

# --- Chat History Management ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Handle User Input and Agent Response ---
if prompt := st.chat_input("Ask me about travel, weather, or hotels..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display agent response in chat message container
    with st.chat_message("assistant"):
        # Show a "thinking" spinner while the agent works
        with st.spinner("Thinking..."):
            response = agent_executor.invoke({"input": prompt})
            response_content = response['output']
            st.markdown(response_content)
    
    # Add agent response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response_content})