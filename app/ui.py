import os
import sys
import json
import uuid
from datetime import datetime
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv(".env.test")

BASE_DIR = Path(__file__).parent.parent
sys.path.append(str(BASE_DIR))

from src.llm_feedback import get_deberta_score

# --- CHAT DATABASE (JSON) SETUP ---
CHATS_DIR = BASE_DIR / "data" / "chats"
CHATS_DIR.mkdir(parents=True, exist_ok=True)

def save_chat(chat_id, messages):
    """Saves the chat to local disk as JSON."""
    serialized = [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content} for m in messages]
    
    # Extract chat title from the first user message (or use default)
    title = "New Chat"
    if len(serialized) > 1:
        first_user_msg = next((m["content"] for m in serialized if m["role"] == "user"), "New Chat")
        title = (first_user_msg[:30] + '...') if len(first_user_msg) > 30 else first_user_msg

    chat_data = {
        "id": chat_id,
        "title": title,
        "updated_at": datetime.now().isoformat(),
        "messages": serialized
    }
    with open(CHATS_DIR / f"{chat_id}.json", "w", encoding="utf-8") as f:
        json.dump(chat_data, f, ensure_ascii=False, indent=4)

def load_chat(chat_id):
    """Loads the chat from the JSON file."""
    with open(CHATS_DIR / f"{chat_id}.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    
    messages = []
    for msg in data["messages"]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))
    return messages

def get_all_chats():
    """Retrieves all chats in descending order by date."""
    chats = []
    for file in CHATS_DIR.glob("*.json"):
        with open(file, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                chats.append({"id": data["id"], "title": data.get("title", "Chat"), "updated_at": data["updated_at"]})
            except Exception:
                pass
    return sorted(chats, key=lambda x: x["updated_at"], reverse=True)

# --- STREAMLIT UI ---
st.set_page_config(page_title="Muhammet Sınacı TOEFL Evaluator", page_icon="🤖", layout="wide")

# Custom CSS to style the sidebar closer to the requested design
st.markdown("""
    <style>
        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background-color: #202123;
        }
        [data-testid="stSidebar"] * {
            color: #ECECF1 !important;
        }
        
        /* New Chat Button */
        div.stButton > button:first-child {
            background-color: transparent;
            border: 1px solid #565869;
            border-radius: 6px;
            color: white !important;
            justify-content: flex-start;
            padding: 10px 15px;
            text-align: left;
        }
        div.stButton > button:hover {
            background-color: #2A2B32;
            border-color: #ECECF1;
        }
        
        /* Chat History List */
        .chat-history-item {
            padding: 10px 15px;
            margin: 5px 0;
            border-radius: 6px;
            cursor: pointer;
            transition: background-color 0.2s ease;
        }
        .chat-history-item:hover {
            background-color: #2A2B32;
        }
        
        /* Remove default button styling for history items */
        .history-btn-container button {
            border: none !important;
            background-color: transparent !important;
            padding: 8px 10px !important;
            font-size: 14px !important;
        }
        .history-btn-container button:hover {
            background-color: #2A2B32 !important;
        }
    </style>
""", unsafe_allow_html=True)


# Initialize State Variables
welcome_message = "Hello! I am your AI assistant for the 2026 TOEFL iBT format. Paste your essay or ask for tips to get started."

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = [AIMessage(content=welcome_message)]

# --- SIDEBAR (CHAT HISTORY) ---
with st.sidebar:
    # Use a container for the new chat button to style it differently
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.current_chat_id = str(uuid.uuid4())
        st.session_state.messages = [AIMessage(content=welcome_message)]
        st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True) # Spacer
    st.markdown("<div style='font-size: 12px; color: #8E8EA0; font-weight: 500; margin-bottom: 10px;'>Chat History</div>", unsafe_allow_html=True)
    
    # List Past Chats
    saved_chats = get_all_chats()
    
    # Use a specific container class for the history buttons for targeted CSS
    st.markdown('<div class="history-btn-container">', unsafe_allow_html=True)
    for chat in saved_chats:
        # Minimalist label
        btn_label = f"💬 {chat['title']}"
        if chat['id'] == st.session_state.current_chat_id:
            btn_label = f"👉 {chat['title']}"
            
        if st.button(btn_label, key=chat['id'], use_container_width=True):
            st.session_state.current_chat_id = chat['id']
            st.session_state.messages = load_chat(chat['id'])
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# --- MAIN CHAT SCREEN ---
st.title("🤖 Muhammet Sınacı TOEFL Evaluator")

# Display Messages
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# User Input
if prompt := st.chat_input("Type your essay or question here..."):
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            groq_key = os.getenv("GROQ_API_KEY")
            if not groq_key:
                st.error("GROQ_API_KEY not found.")
                st.stop()
            
            llm = ChatGroq(model_name="openai/gpt-oss-120b", temperature=0.3, api_key=groq_key)
            word_count = len(prompt.split())
            
            # Dynamic Routing
            if word_count > 30:
                score = get_deberta_score(prompt)
                sys_instruction = f"Your name is 'Muhammet Sınacı TOEFL Evaluator'. The DeBERTa algorithm gave this essay {score}/6.0. State the score and analyze the errors based on the 2026 format."
            else:
                sys_instruction = "Your name is 'Muhammet Sınacı TOEFL Evaluator'. The user wants revisions, vocabulary, templates, or tips related to the past text. Do not invent scores, just help directly based on the 2026 format."
            
            messages_for_llm = [SystemMessage(content=sys_instruction)] + st.session_state.messages
            
            try:
                response = llm.invoke(messages_for_llm)
                st.markdown(response.content)
                st.session_state.messages.append(AIMessage(content=response.content))
                
                # Save chat to JSON on every message
                save_chat(st.session_state.current_chat_id, st.session_state.messages)
            except Exception as e:
                st.error(f"API Error: {e}")