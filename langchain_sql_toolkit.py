import logging
import sys
import os
from enum import Enum
import pandas as pd
import openai

from langchain_utils import connect_db
from select_llm import LLM_TYPE, myLLM

#logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
#logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

openai.api_key = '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'
os.environ['OPENAI_API_KEY'] = openai.api_key

from langchain.globals import set_debug
# set_debug(True)

from langchain.llms import OpenAI
from langchain.llms import LlamaCpp

from langchain.prompts.chat import ChatPromptTemplate, PromptTemplate
from langchain.schema import BaseOutputParser
from langchain.prompts import ChatPromptTemplate

from langchain.chat_models import ChatOllama, ChatOpenAI
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

from langchain.agents.agent_toolkits.sql.toolkit import SQLDatabaseToolkit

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
LLAMA2_MODEL = '13B-chat'


def run_query(query: str, db: SQLDatabase):
    return db.run(query)




if __name__ == '__main__':
    def execute_sql_toolkit():
        sql_toolkit = SQLDatabaseToolkit(db=db, llm=llm)
        sql_toolkit.get_tools()

        sqldb_agent = create_sql_agent(
            llm=llm,
            toolkit=sql_toolkit,
            agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
        )

        final_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",
                 """
                  You are a helpful AI assistant expert in querying SQL Database to find answers to user's question 
                  about app and profile connections. 

                  Context: the wefitter_data_appconnection table contains information on app connections.
                  the wefitter_data_profileconnection table contains information on profile connections.
                  the wefitter_core_app table describes detail information on the app for instance the name.

                  An active connection means that its status is active.

                 """
                 ),
                ("user", "{question}\n ai: "),
            ]
        )

        sqldb_agent.run(final_prompt.format(
            question="How many active app connections has the OuraTest app?"
        ))

    db = connect_db(['wefitter_data_appconnection', 'wefitter_data_profileconnection', 'wefitter_core_app'])
    my_llm = myLLM(LLM_TYPE.LANGCHAIN)
    llm = OpenAI(temperature=0)
    llmx = my_llm.llm
    # TODO: JUST DOES NOT SEEM TO WORK WELL WITH OTHER THAN OPENAI MODELS
    execute_sql_toolkit()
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
    modelx = my_llm.llm

    sql_response = (
            RunnablePassthrough.assign(schema=get_schema)
            | prompt
            | model.bind(stop=["\nSQLResult:"])
            | StrOutputParser()
    )

    resp = sql_response.invoke({"question": "How many active app connections has the OuraTest app?"})
    print(resp)

    exit(0)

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
            | model
    )
    resp = full_chain.invoke({"question": "How many app connections are there?"})
    print(resp)


