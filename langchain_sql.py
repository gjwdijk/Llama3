import logging
import sys
import os
from enum import Enum
import pandas as pd
import openai

#logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
#logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

openai.api_key = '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'
os.environ['OPENAI_API_KEY'] = openai.api_key

from langchain.llms import OpenAI
from langchain.llms import LlamaCpp

from langchain.prompts.chat import ChatPromptTemplate, PromptTemplate
from langchain.schema import BaseOutputParser
from langchain.prompts import ChatPromptTemplate

from langchain.chat_models import ChatOllama, ChatOpenAI
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler


from langchain.agents import create_sql_agent
from langchain.agents.agent_toolkits import SQLDatabaseToolkit
from langchain.sql_database import SQLDatabase
# from langchain.llms.openai import OpenAI
from langchain.llms import Ollama
from langchain.agents import AgentExecutor
from langchain.agents.agent_types import AgentType
from langchain.chat_models import ChatOpenAI, ChatOllama
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_experimental.sql import SQLDatabaseChain, SQLDatabaseSequentialChain

# LLAMA2_MODEL = '13B-chat'
LLAMA2_MODEL = '13B'



def run_query(query: str, db: SQLDatabase):
    return db.run(query)


if __name__ == '__main__':
    from langchain.globals import set_debug
    set_debug(False)
    db_user = "wefitter"
    db_password = "Fr3nsp"  # Enter you password database password here
    db_host = "127.0.0.1"
    db_name = "wefitter"  # name of the database
    db_port = "3306"  # specify your port here
    connection_uri = f"mysql+pymysql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
    db = SQLDatabase.from_uri(connection_uri, include_tables=['wefitter_data_appconnection', 'wefitter_data_profileconnection'])
    llm = OpenAI(temperature=0)
    llmx = Ollama(model=f"llama2:{LLAMA2_MODEL}", temperature=0, verbose=False)
    MY_LLAMA2_DIR = '/Volumes/SanDisk_ExtremePro_55AF/llama2/'
    LLAMA2_MODEL = '13B-chat'
    model_path = f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin"

    llm = LlamaCpp(model_path=model_path, max_tokens=4096, n_ctx=5000, n_gpu_layers=20, verbose=False)
    # db_chain = SQLDatabaseChain(llm=llm, database=db, verbose=True)
    db_chain = SQLDatabaseChain.from_llm(llm=llm, db=db, verbose=True)
    db_chain.run("Show me the first 3 app connections")
    exit(0)

    def get_schema(_):
        return db.get_table_info()

    template = """Based on the table schema below, write a SQL query that would answer the user's question:
    {schema}

    Question: {question}
    SQL Query:"""
    prompt = ChatPromptTemplate.from_template(template)

    print(get_schema)
    model = ChatOpenAI(model="gpt-4")
    model = ChatOllama(model=f"llama2:{LLAMA2_MODEL}")

    sql_response = (
            RunnablePassthrough.assign(schema=get_schema)
            | prompt
            | model.bind(stop=["\nSQLResult:"])
            | StrOutputParser()
    )

    resp = sql_response.invoke({"question": "How many app connections are there?"})
    print(resp)

    template = """Based on the table schema below, question, sql query, and sql response, write a natural language response:
    {schema}

    Question: {question}
    SQL Query: {query}
    SQL Response: {response}"""
    prompt_response = ChatPromptTemplate.from_template(template)
    full_chain = (
            RunnablePassthrough.assign(query=sql_response)
            | RunnablePassthrough.assign(
                schema=get_schema,
                response=lambda x: db.run(x["query"]),
            )
            | prompt_response
            | modelx
    )
    resp = full_chain.invoke({"question": "How many app connections are there?"})
    print(resp)


    exit(0)

    # llm = Ollama(model=f"llama2:{LLAMA2_MODEL}")
    callback_manager = CallbackManager([StreamingStdOutCallbackHandler(),])

    llm2 = Ollama(model=f"llama2:{LLAMA2_MODEL}",
                 verbose=True,
                 callback_manager=callback_manager)

    toolkit = SQLDatabaseToolkit(db=db, llm=llm)

    agent_executor = create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        verbose=True,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors=True
    )

    agent_executor.run("print the first 3 records of the wefitter_data_profileconnection table")
    exit(0)

    class CommaSeparatedListOutputParser(BaseOutputParser):
        """Parse the output of an LLM call to a comma-separated list."""

        def parse(self, text: str):
            """Parse the output of an LLM call."""
            return text.strip().split(", ")

    template = """You are a helpful assistant who generates comma separated lists.
    A user will pass in a category, and you should generate 5 objects in that category in a comma separated list.
    ONLY return a comma separated list, and nothing more."""
    human_template = "{text}"

    chat_prompt = ChatPromptTemplate.from_messages([
        ("system", template),
        ("human", human_template),
    ])
    chat_model = ChatOllama(model="llama2:13b-chat",
                            callback_manager=CallbackManager([StreamingStdOutCallbackHandler()]))

    chain = chat_prompt | chat_model | CommaSeparatedListOutputParser()
    response = chain.invoke({"text": "kitesurf brands"})
    # print(response)
    print("\n")

