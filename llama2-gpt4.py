from llama_index.indices.struct_store import JSONQueryEngine, NLSQLTableQueryEngine
from llama_index.query_engine import RetrieverQueryEngine

from load_documents import load_lc_documents, load_li_documents, load_li_documents_dict, generate_json, generate_data
from utils import make_json, make_json_schema

import openai

from llama_cpp import Llama

from llama_index.llms import OpenAI, HuggingFaceLLM
from llama_index.llms import LlamaCPP
from llama_index import SimpleDirectoryReader, GPTVectorStoreIndex, LLMPredictor, ServiceContext, PromptHelper, \
    StorageContext, GPTListIndex, GPTTreeIndex, VectorStoreIndex, SummaryIndex, GPTSQLStructStoreIndex

from langchain.llms import LlamaCpp
# from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.chains.question_answering import load_qa_chain

# from testdata import json_value, json_schema
from prompts import custom_completion_to_prompt, messages_to_prompt, query_wrapper_prompt

MY_DATA_DIR = '/Users/gjwdijk/Texcel Dropbox/Gert-Jan Van Dijk/GJShared/Backup/Phaitality/Transactie april 2023/Final legal documents'
MY_LLAMA2_DIR = '/Volumes/SanDisk_ExtremePro_55AF/llama2/'
LLAMA2_MODEL = '13B-chat'

model_path = f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin"

openai.api_key = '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'


from load_documents import generate_data
from chat_to_sql import chat_to_sql, mysql_init_db

if __name__ == '__main__':
    mysql_engine, sql_database = mysql_init_db()
    generate_data()
    json_value, json_schema = generate_json()
    lc_documents = load_lc_documents()

    # documents, nodes = load_li_documents()
    # exit(0)

    """ 
    # LANGCHAIN
    # Callbacks support token-wise streaming
    callback_manager = CallbackManager([StreamingStdOutCallbackHandler()])
    # Make sure the model path is correct for your system!

    llm = LlamaCpp(
        model_path=f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin",
        n_gpu_layers=1,
        n_ctx=5000,
        temperature=0.75,
        max_tokens=4096,
        top_p=1,
        callback_manager=callback_manager,
        query_wrapper_prompt=query_wrapper_prompt,
        verbose=True,  # Verbose is required to pass to the callback manager
    )
    """
    # LLAMAINDEX
    llm = LlamaCPP(model_path=model_path, temperature=0.1, max_new_tokens=5000,
                   context_window=20000, model_kwargs={"n_gpu_layers": 20},
                   completion_to_prompt=custom_completion_to_prompt,
                   messages_to_prompt=messages_to_prompt,
                   verbose=True,)


    # llm = OpenAI(model="gpt-4")
    llm_predictor = LLMPredictor(llm=llm, query_wrapper_prompt=query_wrapper_prompt)

    # define prompt configuration
    max_input_size = 10000
    num_output = 1000
    max_chunk_overlap = 0
    prompt_helper = PromptHelper(num_output=num_output, chunk_overlap_ratio=max_chunk_overlap / max_input_size)

    service_context = ServiceContext.from_defaults(llm_predictor=llm_predictor, prompt_helper=prompt_helper,)
    """
    llm = OpenAI(model="gpt-4")
    service_context = ServiceContext.from_defaults(llm=llm)
    nl_query_engine = JSONQueryEngine(
        json_value=json_value,
        json_schema=json_schema,
        service_context=service_context,
        synthesize_response=False,
    )
    while True:
        prompt = input("Type prompt...")
        response = nl_query_engine.query(prompt)
        print(response)
    """

    #documents = load_li_documents()
    documents, nodes = load_li_documents_dict()
    # initialize sample QA chain
    """
    lc_documents = load_lc_documents()
    qa_chain = load_qa_chain(llm=llm)
    question = "show me the data for date 2022-03-10?"
    answer = qa_chain.run(input_documents=lc_documents, question=question)
    exit(0)
    """

    from llama_index import SQLDatabase
    from load_documents import engine

    sql_llm_predictor = LLMPredictor(llm=llm)
    sql_service_context = ServiceContext.from_defaults(llm_predictor=sql_llm_predictor,)

    sql_database = SQLDatabase(engine, include_tables=["daily_summaries"])
    sql_query_engine_0 = NLSQLTableQueryEngine(
        sql_database=sql_database,
        tables=["daily_summaries",],
        service_context=sql_service_context
    )

    from llama_index.retrievers import NLSQLRetriever

    # default retrieval (return_raw=True)
    nl_sql_retriever = NLSQLRetriever(
        sql_database, tables=["daily_summaries"], service_context=sql_service_context, return_raw=True
    )
    sql_query_engine = RetrieverQueryEngine.from_args(nl_sql_retriever)

    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(documents)
    summary_index = SummaryIndex(documents, storage_context=storage_context, service_context=service_context)
    # vector_index = VectorStoreIndex(documents, storage_context=storage_context, service_context=service_context)

    from llama_index.tools.query_engine import QueryEngineTool

    list_query_engine = summary_index.as_query_engine(
        response_mode="tree_summarize",
        use_async=True,
    )
    list_tool = QueryEngineTool.from_defaults(
        query_engine=list_query_engine,
        description=(
            "Useful for summarization questions"
        ),
    )

    """
    vector_tool = QueryEngineTool.from_defaults(
        query_engine=vector_index.as_query_engine(),
        description=(
            "Useful for retrieving specific context the dataset"
        ),
    )

    from llama_index.query_engine.router_query_engine import RouterQueryEngine
    from llama_index.selectors.llm_selectors import (
        LLMSingleSelector,
        LLMMultiSelector,
    )
    from llama_index.selectors.pydantic_selectors import (
        PydanticMultiSelector,
        PydanticSingleSelector,
    )

    router_query_engine = RouterQueryEngine(
        selector=PydanticSingleSelector.from_defaults(),
        query_engine_tools=[
            list_tool,
            vector_tool,
        ],
        service_context=service_context
    )
    """

    # index = GPTVectorStoreIndex.from_documents(documents, service_context=service_context)
    index = GPTListIndex.from_documents(documents, service_context=service_context)
    # query_engine = index.as_query_engine(retriever_mode="embedding", verbose=True)
    # index = GPTTreeIndex.from_documents(documents, service_context=service_context)
    query_engine = index.as_query_engine()

    while True:
        prompt = input("Type prompt...")
        response = sql_query_engine.query(prompt)
        print(response.metadata.get('sql_query'))
        print(response)

