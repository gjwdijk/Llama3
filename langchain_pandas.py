import os
import pandas as pd
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain.chat_models import ChatOpenAI
from langchain.agents.agent_types import AgentType
from langchain.llms import OpenAI
from langchain.llms import LlamaCpp

from langchain.llms import OpenAI
import openai

openai.api_key = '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'
os.environ['OPENAI_API_KEY'] = openai.api_key


base_dir = '/Volumes/Samsung_X5/WeFitter/Gymstory'
parquet_filename = f'{base_dir}/THAAW-2378_daily_summary.parquet'
output_dir = 'examples/csv'

field_names = ['date', 'steps', 'calories', 'distance']
strava = 'weconnect.strava'

if __name__ == '__main__':
    df = pd.read_parquet(parquet_filename)

    MY_LLAMA2_DIR = '/Volumes/SanDisk_ExtremePro_55AF/llama2/'
    LLAMA2_MODEL = '13B-chat'
    model_path = f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin"

    llm = ChatOpenAI(temperature=0, model="gpt-4")
    agent_type = AgentType.OPENAI_FUNCTIONS
    llm = LlamaCpp(model_path=model_path, max_tokens=4096, n_ctx=5000, n_gpu_layers=20, verbose=False)
    agent_type = AgentType.ZERO_SHOT_REACT_DESCRIPTION
    agent = create_pandas_dataframe_agent(
        llm=llm,
        df=df[:1000],
        verbose=True,
        agent_type=agent_type,
    )
    agent.run("what is the average distance per day?")
    # print(df[:1000].groupby('date').agg({'distance': 'mean'}))
