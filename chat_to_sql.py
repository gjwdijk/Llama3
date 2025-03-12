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
    table_names = []

    def __init__(self, service_context: ServiceContext, type: SQL_ENGINE_TYPE = SQL_ENGINE_TYPE.NLSQLTableQueryEngine ):
        self.service_context = service_context
        self.mysql_engine_type = type
        # self.init_db()
        prompt_prefix = "Dialect: {dialect}\n\n"
        prompt_suffix = generate_prompt_sql(input="{query_str}", context="{schema}", output="")
        self.mysql_prompt = Prompt(prompt_prefix + prompt_suffix)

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
        self.table_names = inspector.get_table_names()
        columns_table = inspector.get_columns(my_table)  # schema is optional
        print([(c['name'], c['type']) for c in columns_table])
        print(my_table in self.table_names)

    def init_db_from_parquet(self, parquet_filename: str, table_name: str, ):
        self.mysql_engine = create_engine("sqlite:///:memory:")
        self.mysql_database = SQLDatabase(self.mysql_engine)
        # metadata_obj = MetaData(bind=engine)
        metadata = MetaData()
        print(f'Reading {parquet_filename}')
        df = pd.read_parquet(parquet_filename)
        # create city SQL table
        # table_name = "daily_summaries"
        print(f'To sql {table_name}: {len(df)} records')
        df[:10000].replace(r'\s+', '1', regex=True).to_sql(
            table_name,
            con=self.mysql_engine,
            if_exists='replace',
            index=False,
            dtype={'date': Date, 'steps': Integer, 'calories': Integer, 'distance': Integer, }
        )
        inspector = inspect(self.mysql_engine)
        table_names = inspector.get_table_names()
        columns_table = inspector.get_columns(my_table)  # schema is optional
        print([(c['name'], c['type']) for c in columns_table])
        print(my_table in table_names)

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
                obj_index.as_retriever(similarity_top_k=2),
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
    """
    my_table = 'daily_summary'
    base_dir = '/Volumes/Samsung_X5/WeFitter/Gymstory'
    parquet_filename = f'{base_dir}/THAAW-2378_daily_summary.parquet'
    sql_engine.init_db_from_parquet(parquet_filename=parquet_filename, table_name=my_table)
    """
    sql_engine.init_sql_engine(tables=sql_engine.table_names, synthesize_response=False)
    # sql_engine.chat_to_sql(f"Show me the records in {my_table} for dates in January 2022?")

    while True:
        prompt = input("Type prompt...")
        sql_engine.chat_to_sql(prompt)

