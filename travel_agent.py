# travel_agent.py (Final Version with Custom Prompt)

import os
import torch
from dotenv import load_dotenv

from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
from peft import PeftModel
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun
import requests

def load_agent():
    """Loads and returns the complete travel agent executor."""
    load_dotenv()
    OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")

    print("Loading fine-tuned model for GPU inference...")
    base_model_id = "google/gemma-2-2b-it"
    adapter_path = os.path.abspath("./my-gemma-travel-model").replace('\\', '/')

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id, quantization_config=bnb_config, device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()

    pipe = pipeline(
        "text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512, eos_token_id=tokenizer.eos_token_id
    )
    llm = HuggingFacePipeline(
    pipeline=pipe,
    model_kwargs={"stop_sequences": ["Observation:"]}
    )

    print("Loading knowledge base...")
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = Chroma(persist_directory="chroma_db", embedding_function=embedding_model)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    @tool
    def hotel_review_search(query: str) -> str:
        """
        Searches a private database of hotel reviews. Use this ONLY for questions about specific 
        hotel features, amenities like pools or breakfast, staff quality, or direct quotes from reviews.
        This tool CANNOT answer questions about pricing, booking, or availability.
        """
        retrieval_qa_prompt = PromptTemplate.from_template(
            "Answer the user's question based ONLY on the following context:\n\n{context}\n\nQuestion: {input}"
        )
        document_chain = create_stuff_documents_chain(llm, retrieval_qa_prompt)
        retrieval_chain = create_retrieval_chain(retriever, document_chain)
        response = retrieval_chain.invoke({"input": query})
        return response.get("answer", "I couldn't find an answer based on the reviews.")

    # ... (get_weather, convert_currency, calculate tools remain the same)
    @tool
    def get_weather(city: str) -> str:
        """Fetches the current weather for a given city."""
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHERMAP_API_KEY}&units=metric"
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            return f"The current weather in {city} is {data['weather'][0]['description']} with a temperature of {data['main']['temp']}°C."
        except Exception as e:
            return f"Error fetching weather: {e}"

    @tool
    def convert_currency(query: str) -> str:
        """Converts amounts between INR, USD, and EUR. Example: '50000 INR to USD'"""
        try:
            parts = query.lower().split()
            amount = float(parts[0].replace(',', ''))
            from_currency = parts[1].upper()
            to_currency = parts[3].upper()
            rates = {"INR": {"USD": 0.012, "EUR": 0.011}, "USD": {"INR": 83.0, "EUR": 0.92}, "EUR": {"USD": 1.08, "INR": 90.0}}
            converted = amount * rates[from_currency][to_currency]
            return f"{amount} {from_currency} is approximately {converted:.2f} {to_currency}."
        except Exception:
            return "Invalid format. Use '[amount] [from_currency] to [to_currency]'."

    @tool
    def calculate(expression: str) -> str:
        """A simple calculator for math expressions."""
        try:
            result = eval(expression, {"__builtins__": None}, {})
            return str(result)
        except Exception as e:
            return f"Calculator error: {e}"

    search_tool = DuckDuckGoSearchRun()

    print("Creating the agent...")
    tools = [hotel_review_search, get_weather, convert_currency, calculate, search_tool]

    # --- CUSTOM PROMPT TEMPLATE ---
    template = """
    You are a helpful travel assistant. Your goal is to answer the user's question by using the tools provided.

    TOOLS:
    ------
    You have access to the following tools:
    {tools}

    RESPONSE FORMAT:
    --------------------
    To use a tool, please use the following format:
    Thought: Do I need to use a tool? Yes. I should use a tool to answer the question.
    Action: The action to take. Must be one of [{tool_names}].
    Action Input: The input to the action.
    Observation: The result of the action.

    When you have a final answer, you MUST use the format:
    Thought: Do I need to use a tool? No. I have the final answer.
    Final Answer: [your final response here]

    IMPORTANT RULES:
    - You MUST base your final answer ONLY on the information from the 'Observation' of your tool calls. Do not use your own knowledge.
    - If a tool provides information, use it. DO NOT apologize or say you cannot access information if a tool is available.

    USER'S QUESTION:
    --------------------
    {input}

    AGENT SCRATCHPAD:
    --------------------
    {agent_scratchpad}
    """
    
    prompt = PromptTemplate.from_template(template)
    
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True, max_iterations=10)
    
    return agent_executor

if __name__ == "__main__":
    agent = load_agent()
    print("\nWelcome to your custom-trained AI Travel Agent!")
    test_query = "What are the top 3 attractions in Paris?"
    print(f"\n--- Running Test Query: {test_query} ---")
    response = agent.invoke({"input": test_query})
    print(f"\n--> Final Answer: {response['output']}")