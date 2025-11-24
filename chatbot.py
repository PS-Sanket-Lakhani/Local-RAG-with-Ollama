"""
Streamlit-based RAG Chatbot using Google Gemini and ChromaDB.
"""

import os
import sys
import datetime
import streamlit as st
import numexpr
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(page_title="Advanced OpenAI RAG Agent", page_icon="✨", layout="wide")

def get_vector_store():
    """
    Initializes and returns the Chroma vector store.
    """
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )
    
    return Chroma(
        collection_name=os.getenv("COLLECTION_NAME"),
        embedding_function=embeddings,
        persist_directory=os.getenv("DATABASE_LOCATION"), 
    )

def get_llm():
    """
    Initializes and returns the Chat Model.
    """
    return ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    )

# Initialize resources
try:
    vector_store = get_vector_store()
    llm = get_llm()
except Exception as e:
    st.error(f"Failed to initialize resources: {e}")
    st.stop()

@tool
def retrieve(query: str):
    """Retrieve information related to a query from the knowledge base."""
    retrieved_docs = vector_store.similarity_search(query, k=3)
    serialized = ""
    for doc in retrieved_docs:
        serialized += f"Source: {doc.metadata.get('source', 'Unknown')}\nContent: {doc.page_content}\n\n"
    return serialized

@tool
def calculator(expression: str):
    """
    Calculates the result of a mathematical expression. 
    Use this for any math questions.
    Examples: "123 * 456", "sqrt(25)", "10 + 5"
    """
    try:
        return str(numexpr.evaluate(expression))
    except Exception as e:
        return f"Error calculating: {e}"

@tool
def get_current_time(query: str = ""):
    """
    Returns the current date and time.
    """
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def initialize_agent():
    """
    Sets up the LangGraph agent.
    """
    # Create a system message for the LLM
    from langchain_core.messages import SystemMessage
    
    system_message = SystemMessage(content="""You are an advanced AI assistant powered by OpenAI. 
    You have access to a knowledge base (via 'retrieve'), a calculator, and the current time.

    Your goal is to provide accurate, helpful, and comprehensive answers.
    Always cite your sources when using the 'retrieve' tool.""")
    
    tools = [retrieve, calculator, get_current_time]
    
    # Create agent with just model and tools
    agent = create_react_agent(llm, tools)
    return agent

def main():
    # Sidebar
    with st.sidebar:
        st.title("✨ Settings")
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
        st.markdown("---")
        st.markdown("**Model:** GPT-3.5 Turbo (Cost-Effective)")
        st.markdown("**Capabilities:**\n- RAG (Knowledge Base)\n- Calculator\n- Time Awareness")

    st.title("✨ Advanced OpenAI RAG Agent")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

    # Chat input
    user_question = st.chat_input("Ask me anything...")

    if user_question:
        # Display user message
        with st.chat_message("user"):
            st.markdown(user_question)
            st.session_state.messages.append(HumanMessage(user_question))

        # Generate response
        agent = initialize_agent()
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Invoke the agent with the current chat history
                    # Add system message at the beginning if not present
                    from langchain_core.messages import SystemMessage
                    
                    messages_to_send = st.session_state.messages.copy()
                    if not messages_to_send or not isinstance(messages_to_send[0], SystemMessage):
                        system_msg = SystemMessage(content="""You are an advanced AI assistant powered by OpenAI. 
You have access to a knowledge base (via 'retrieve'), a calculator, and the current time.
Your goal is to provide accurate, helpful, and comprehensive answers.
Always cite your sources when using the 'retrieve' tool.""")
                        messages_to_send.insert(0, system_msg)
                    
                    response = agent.invoke({"messages": messages_to_send})
                    
                    # The output contains the full list of messages, the last one is the AI response
                    ai_message_content = response["messages"][-1].content
                    
                    st.markdown(ai_message_content)
                    st.session_state.messages.append(AIMessage(ai_message_content))
                except Exception as e:
                    st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
