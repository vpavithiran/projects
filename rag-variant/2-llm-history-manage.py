# ✅  Version: LLM with History, No Retrieval
# 📦 Environment Setup
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq

# 🔑 LLM
groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(groq_api_key=groq_api_key, model_name="Llama3-8b-8192")

# 📝 Prompt Template with History
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

system_prompt = (
    "You are a helpful assistant that answers questions conversationally. "
    "Keep answers short and relevant. Use a friendly tone."
)

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# 🔗 Chain: Prompt → LLM
chain = chat_prompt | llm

# 🗂️ Chat History Handling (LangChain built-in)
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# In-memory store for multiple sessions
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# 📦 Wrap chain with history manager
chatbot_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)

# 🚀 Ask questions with preserved history
response1 = chatbot_with_history.invoke(
    {"input": "What is Task Decomposition?"},
    config={"configurable": {"session_id": "abc123"}}
)
print(response1["answer"])

response2 = chatbot_with_history.invoke(
    {"input": "Can you explain it with more details?"},
    config={"configurable": {"session_id": "abc123"}}
)
print(response2["answer"])
