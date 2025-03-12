import logging
import sys
from enum import Enum
import pandas as pd

import openai

from llama_index import SQLDatabase, ServiceContext, Prompt, GPTVectorStoreIndex, VectorStoreIndex, LLMPredictor
from llama_index.callbacks import LlamaDebugHandler, CallbackManager
from llama_index.indices.struct_store.sql_query import NLSQLTableQueryEngine, SQLTableRetrieverQueryEngine
from llama_index.objects import SQLTableSchema, SQLTableNodeMapping, ObjectIndex
from llama_index.embeddings import HuggingFaceEmbedding

from IPython.display import Markdown, display

from sqlalchemy import select, create_engine, MetaData, Table, inspect
from sqlalchemy import Engine, Date, Integer

from select_llm import LLM_TYPE, myLLM

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

from langchain.agents import AgentType, create_sql_agent, initialize_agent
from langchain.agents.agent_toolkits import SQLDatabaseToolkit
from langchain.utilities import SQLDatabase
from langchain.llms.openai import OpenAI
from langchain.llms import Ollama
from langchain.agents import AgentExecutor
from langchain.chat_models import ChatOpenAI, ChatOllama
from langchain.agents.agent_toolkits import PlayWrightBrowserToolkit
from langchain.tools.playwright.utils import (
    create_async_playwright_browser,
    create_sync_playwright_browser, # A synchronous browser is available, though it isn't compatible with jupyter.
)

response_template = """
## Question

{question}

## Answer
```
{response}
```
## Generated SQL Query
```
{sql}
```
"""

def generate_prompt_sql(input, context, output=""):
    return f"""You are a powerful text-to-SQL model. Your job is to answer questions about a database. You are given a question and context regarding one or more tables. 

You must output the SQL query that answers the question.

### Input:
{input}

### Context:
{context}

### Response:
{output}"""


my_table = 'wefitter_data_profileconnection'


# class syntax
class SQL_ENGINE_TYPE(Enum):
    NLSQLTableQueryEngine = 1
    SQLTableRetrieverQueryEngine = 2


class ChatMySQL:
    service_context: ServiceContext = None
    mysql_database: SQLDatabase = None
    mysql_engine: Engine = None
    mysql_engine_type: SQL_ENGINE_TYPE = None
    mysql_query_engine: [NLSQLTableQueryEngine|SQLTableRetrieverQueryEngine] = None
    mysql_prompt: Prompt = None

    def __init__(self, service_context: ServiceContext, type: SQL_ENGINE_TYPE = SQL_ENGINE_TYPE.NLSQLTableQueryEngine ):
        self.service_context = service_context
        self.mysql_engine_type = type
        # self.init_db()
        """
        prompt_prefix = "Dialect: {dialect}\n\n"
        prompt_suffix = generate_prompt_sql(input="{query_str}", context="{schema}", output="")
        self.mysql_prompt = Prompt(prompt_prefix + prompt_suffix)
        """

    def init_db(self):
        # Docker mysql database running on localhost:3306
        db_user = "wefitter"
        db_password = "Fr3nsp"  # Enter you password database password here
        db_host = "127.0.0.1"
        db_name = "wefitter"  # name of the database
        db_port = "3306"  # specify your port here
        connection_uri = f"mysql+pymysql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
        self.mysql_engine = create_engine(connection_uri)
        self.mysql_database = SQLDatabase(self.mysql_engine)
        inspector = inspect(self.mysql_engine)
        table_names = inspector.get_table_names()
        columns_table = inspector.get_columns(my_table)  # schema is optional
        print([(c['name'], c['type']) for c in columns_table])
        print(my_table in table_names)

    def init_db_from_parquet(self, parquet_filename: str, table_name: str, ):
        db = SQLDatabase.from_uri("sqlite:///:memory:")
        self.mysql_engine = create_engine("sqlite:///:memory:")
        self.mysql_database = db
        # metadata_obj = MetaData(bind=engine)
        metadata = MetaData()
        print(f'Reading {parquet_filename}')
        df = pd.read_parquet(parquet_filename)
        # create city SQL table
        # table_name = "daily_summaries"
        print(f'To sql {table_name}: {len(df)} records')
        df[:100].replace(r'\s+', '1', regex=True).to_sql(
            table_name,
            con=self.mysql_engine,
            if_exists='replace',
            index=False,
            dtype={'date': Date, 'steps': Integer, 'calories': Integer, 'distance': Integer, }
        )
        inspector = inspect(self.mysql_engine)
        table_names = inspector.get_table_names()
        print(table_names)
        columns_table = inspector.get_columns(my_table)  # schema is optional
        print([(c['name'], c['type']) for c in columns_table])
        print(my_table in table_names)

    def _handle_error(self, error) -> str:
        return str(error)[:50]

    def agent_executor(self):
        llm = Ollama(model="llama2:13b-chat")
        # llm = ChatOpenAI(model="gpt-4")
        toolkit = SQLDatabaseToolkit(db=self.mysql_database, llm=llm)
        # from langchain.chains import create_sql_query_chain
        # db_chain = SQLDatabaseChain.from_llm(llm=llm, db=self.mysql_database)
        tools = toolkit.get_tools()
        executor = create_sql_agent(
            llm=llm,
            toolkit=toolkit,
            verbose=True,
            agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            handle_parsing_errors=self._handle_error
        )
        #executor.run('describe the wefitter_data_profileconnection table')
        #exit(0)
        executor2 = initialize_agent(
            llm=llm,
            tools=tools,
            verbose=True,
            agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            handle_parsing_errors=self._handle_error
        )
        return executor

    def init_sql_engine(self, tables: list[str] | None = None, synthesize_response: bool = True,):
        if self.mysql_engine_type == SQL_ENGINE_TYPE.NLSQLTableQueryEngine:
            self.mysql_query_engine = NLSQLTableQueryEngine(
                sql_database=self.mysql_database,
                tables=tables,
                text_to_sql_prompt=self.mysql_prompt,
                synthesize_response=synthesize_response,
                service_context=self.service_context,
            )
        elif self.mysql_engine_type == SQL_ENGINE_TYPE.SQLTableRetrieverQueryEngine:
            # We construct a SQLTableRetrieverQueryEngine.
            # Note that we pass in the ObjectRetriever so that we can dynamically retrieve the table during query-time.
            # ObjectRetriever: A retriever that retrieves a set of query engine tools.
            # load all table definitions
            metadata_obj = MetaData()
            metadata_obj.reflect(self.mysql_engine)
            table_node_mapping = SQLTableNodeMapping(self.mysql_database)

            table_schema_objs = []
            for table_name in metadata_obj.tables.keys():
                table_schema_objs.append(SQLTableSchema(table_name=table_name))

            # We dump the table schema information into a vector index.
            # The vector index is stored within the context builder for future use.
            obj_index = ObjectIndex.from_objects(
                table_schema_objs,
                table_node_mapping,
                VectorStoreIndex,
                service_context=self.service_context,
            )
            self.mysql_query_engine = SQLTableRetrieverQueryEngine(
                self.mysql_database,
                obj_index.as_retriever(similarity_top_k=1),
                service_context=self.service_context,
                text_to_sql_prompt=self.mysql_prompt,
                synthesize_response=synthesize_response,
            )

    def chat_to_sql(self, question: str | list[str], tables: list[str] | None = None, synthesize_response: bool = True,):
        try:
            response = self.mysql_query_engine.query(question)
            response_md = str(response)
            sql = response.metadata["sql_query"]
        except Exception as ex:
            response_md = "Error"
            sql = f"ERROR: {str(ex)}"

        print(response_template.format(
            question=question,
            response=response_md,
            sql=sql,
        ))
        # shreturn response_template


if __name__ == '__main__':

    my_llm = myLLM(LLM_TYPE.OLLAMA)
    llama_debug = LlamaDebugHandler(print_trace_on_end=True)
    callback_manager = CallbackManager([llama_debug])

    # loads BAAI/bge-small-en-v1.5
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    # Local embeddings to prevent from OpenAI embeddings to be used ...
    # service_context = ServiceContext.from_defaults(llm=my_llm.llm, embed_model="local", callback_manager=callback_manager)
    service_context = ServiceContext.from_defaults(llm=my_llm.llm, embed_model=embed_model, callback_manager=callback_manager)

    sql_engine = ChatMySQL(type=SQL_ENGINE_TYPE.SQLTableRetrieverQueryEngine, service_context=service_context)
    sql_engine.init_db()  # to init wefitter mysql db from (my) docker
    my_table = 'daily_summary'
    base_dir = '/Volumes/Samsung_X5/WeFitter/Gymstory'
    parquet_filename = f'{base_dir}/THAAW-2378_daily_summary.parquet'
    # sql_engine.init_db_from_parquet(parquet_filename=parquet_filename, table_name=my_table)
    my_table = 'wefitter_gamification_leaderboardscore'
    my_extra_tables = ['wefitter_gamification_challenge', 'wefitter_data_appconnection', 'wefitter_core_profile']
    tables = [my_table] + my_extra_tables
    # sql_engine.init_db()
    # sql_engine.init_sql_engine(tables=tables, synthesize_response=True)
    agent_executor = sql_engine.agent_executor()

    # sql_engine.chat_to_sql(f"Show me the records in {my_table} for dates in January 2022?")

    while True:
        prompt = input("Type prompt...")
        # sql_engine.chat_to_sql(prompt)
        agent_executor.run(prompt)

