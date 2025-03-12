import pandas as pd
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_ollama import ChatOllama

base_dir = '/Volumes/Samsung_X5/WeFitter/Gymstory'
parquet_filename = f'{base_dir}/THAAW-2378_daily_summary.parquet'

if __name__ == '__main__':
    # 1. Laad de Parquet-data
    df = pd.read_parquet(parquet_filename)

    # 2. Initialiseer Llama 3 via Ollama
    llm = ChatOllama(
        model="llama3",
        temperature=0,
        num_ctx=8192  # Context window instellen
    )

    # 3. Maak de Pandas Agent aan (zonder AgentType import)
    agent = create_pandas_dataframe_agent(
        llm=llm,
        df=df[:1000],
        verbose=True,
        # "tool-calling" is de moderne opvolger die perfect werkt met ChatOllama + Llama 3
        agent_type="tool-calling",
        allow_dangerous_code=True  # Verplicht in recente LangChain versies
    )

    # 4. Voer de query uit
    agent.invoke({"input": "what is the average distance per day?"})
