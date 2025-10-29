# ✅ Final Version: LLM-Only QA (No Retriever, No History)
# 📦 Environment Setup
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq

# 🧠 Load Groq LLM (LLaMA3)
groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(groq_api_key=groq_api_key, model_name="Llama3-8b-8192")

# 📝 Prompt Template
from langchain_core.prompts import ChatPromptTemplate

system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Answer the following question in three sentences maximum, and keep it concise."
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# ⚙️ Simple Chain
from langchain_core.runnables import RunnableMap

llm_chain = prompt | llm

# 🚀 Run
response = llm_chain.invoke({"input": "What is Task Decomposition?"})
print(response.content)

# 🔁 Optional follow-up (still stateless)
response2 = llm_chain.invoke({"input": "Explain it with an example."})
print(response2.content)
