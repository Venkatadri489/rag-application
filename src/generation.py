import os
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# Use a default fallback model class when no API key is provided
class MockLLM:
    def invoke(self, prompt: str) -> str:
        return f"[Mocked Answer]: I am a mock LLM because OPENAI_API_KEY is missing. Your prompt was: {prompt[:50]}..."

def get_llm():
    """Initializes the LLM based on available API keys."""
    if os.environ.get("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    else:
        return MockLLM()

def generate_answer(question: str, context: str) -> str:
    """
    Creates a prompt with the context and question, then generates an answer.
    """
    template = """
    You are a helpful AI assistant. Use the following pieces of retrieved context to answer the question.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    
    Context: {context}
    
    Question: {question}
    
    Answer:
    """
    
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])
    llm = get_llm()
    
    if isinstance(llm, MockLLM):
        # Handle mock directly as it doesn't use the standard Langchain runnable protocol
        formatted_prompt = prompt.format(context=context, question=question)
        return llm.invoke(formatted_prompt)
        
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    
    return answer
