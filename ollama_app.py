
import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="Simple Q&A Chatbot with ollama"

prompt= ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("user", "Question:{question}")
    ]
)

def generate_response(question, model_name, temperature, max_tokens):
    llm= Ollama(
        model= model_name,
        temperature=temperature,
        num_predict=max_tokens
    )

    ouput_parser =StrOutputParser()
    chain= prompt|llm|ouput_parser
    answer= chain.invoke({'question': question})
    return answer


st.title("Enhanced Q&A Chatbot with Ollama")

model_name= st.sidebar.selectbox("Select open source model",["llama3:latest", "gemma3:1b"])


temperature= st.sidebar.slider("Temperature", min_value =0.0, max_value=1.0, value=0.7)
max_tokens= st.sidebar.slider("Max Tokens",min_value =50, max_value=300, value=150 )

st.write("Go ahead and ask any question")
user_input= st.text_input("you:")

if user_input:
    response=generate_response(user_input,model_name, temperature, max_tokens)
    st.write(response)
else:
    st.write("Please provide the user input")
