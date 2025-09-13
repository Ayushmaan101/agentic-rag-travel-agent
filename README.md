# 🤖 Rapid AI Travel Agent

This project is a prototype of an advanced, agentic RAG (Retrieval-Augmented Generation) system designed to function as an AI travel assistant. It leverages a custom fine-tuned language model and a suite of dynamic tools to answer complex, multi-step travel queries.

##  Features

* **Multi-Tool Agent:** Autonomously decides which of its 5 tools to use (Weather, Currency, Calculator, Web Search, and a RAG Knowledge Base).
* **Custom Fine-Tuned Model:** Powered by a `google/gemma-2-2b-it` model fine-tuned on a custom travel Q&A dataset for specialized performance.
* **Retrieval-Augmented Generation (RAG):** Answers hotel-specific questions using a knowledge base of over 5,000 real reviews, stored in a ChromaDB vector store to prevent hallucinations.
* **Interactive UI:** A user-friendly chat interface built with Streamlit.

##  Tech Stack

* **LLM & Fine-Tuning:** Python, PyTorch, Hugging Face (`transformers`, `peft`, `datasets`), QLoRA
* **Agent Framework:** LangChain
* **Knowledge Base:** ChromaDB, Sentence-Transformers
* **UI:** Streamlit
* **Environment:** Conda, Google Colab (for GPU training)

##  Setup and Usage

1.  Clone the repository:
    ```bash
    git clone [https://github.com/YourUsername/Your-Repo-Name.git](https://github.com/YourUsername/Your-Repo-Name.git)
    cd Your-Repo-Name
    ```
2.  Create and activate the Conda environment:
    ```bash
    conda create --name travel_agent python=3.12
    conda activate travel_agent
    ```
3.  Install dependencies (ensure PyTorch+CUDA is installed separately as per official docs):
    ```bash
    pip install -r requirements.txt
    ```
4.  Create a `.env` file with your `OPENWEATHERMAP_API_KEY`.
5.  Run the Streamlit application:
    ```bash
    streamlit run app.py
    ```