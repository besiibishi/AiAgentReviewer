import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = Ollama(model="llama3.2")

template = """
You are an expert in answering questions about a restaurant.

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

st.set_page_config(page_title="Restaurant Review Agent", layout="wide")
st.title("🍽️ Restaurant Review Assistant")
st.markdown("Ask anything about the restaurant experience, based on real reviews.")

question = st.text_input("💬 Ask a question:", placeholder="e.g., What do customers say about the food quality?")

if question:
    with st.spinner("Thinking..."):
        reviews = retriever.invoke(question)
        result = chain.invoke({"reviews": reviews, "question": question})

    st.markdown("### 🤖 Answer")
    st.write(result)

    st.markdown("### 🔍 Reviews used in the answer")
    for i, doc in enumerate(reviews):
        st.markdown(f"**Review {i+1}:** {doc.page_content}")
