import json
import os
import pickle
import pandas as pd
from pathlib import Path

from langchain.document_loaders import CSVLoader
from langchain.text_splitter import CharacterTextSplitter

from utils import make_json, make_json_schema

import openai

from llama_cpp import Llama

from llama_index import VectorStoreIndex, LLMPredictor, PromptHelper, ServiceContext, SimpleDirectoryReader,\
    download_loader, GPTVectorStoreIndex
from llama_index.indices.struct_store import GPTPandasIndex, PandasIndex, JSONQueryEngine
from llama_index.query_engine.pandas_query_engine import PandasQueryEngine
from llama_index.llm_predictor import LLMPredictor
from llama_index.llms import OpenAI, HuggingFaceLLM
from llama_index.prompts import PromptTemplate
from llama_index.llms.llama_utils import messages_to_prompt, completion_to_prompt
from llama_index.llms import LlamaCPP

# from langchain.llms import LlamaCpp
# from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.chains.question_answering import load_qa_chain

MY_DATA_DIR = '/Users/gjwdijk/Texcel Dropbox/Gert-Jan Van Dijk/GJShared/Backup/Phaitality/Transactie april 2023/Final legal documents'
MY_LLAMA2_DIR = '/Volumes/SanDisk_ExtremePro_55AF/llama2/'
# LLAMA2_MODEL = '70B-chat'
LLAMA2_MODEL = '13B-chat'


openai.api_key = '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'

json_filename = 'examples/json/x.json'

# Test on some sample data
json_value = {
    "blogPosts": [
        {"id": 1, "title": "First blog post", "content": "This is my first blog post"},
        {
            "id": 2,
            "title": "Second blog post",
            "content": "This is my second blog post",
        },
    ],
    "comments": [
        {"id": 1, "content": "Nice post!", "username": "jerry", "blogPostId": 1},
        {
            "id": 2,
            "content": "Interesting thoughts",
            "username": "simon",
            "blogPostId": 2,
        },
        {
            "id": 3,
            "content": "Loved reading this!",
            "username": "simon",
            "blogPostId": 2,
        },
    ],
}

# JSON Schema object that the above JSON value conforms to
json_schema = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "description": "Schema for a very simple blog post app",
    "type": "object",
    "properties": {
        "blogPosts": {
            "description": "List of blog posts",
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {
                        "description": "Unique identifier for the blog post",
                        "type": "integer",
                    },
                    "title": {
                        "description": "Title of the blog post",
                        "type": "string",
                    },
                    "content": {
                        "description": "Content of the blog post",
                        "type": "string",
                    },
                },
                "required": ["id", "title", "content"],
            },
        },
        "comments": {
            "description": "List of comments on blog posts",
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {
                        "description": "Unique identifier for the comment",
                        "type": "integer",
                    },
                    "content": {
                        "description": "Content of the comment",
                        "type": "string",
                    },
                    "username": {
                        "description": "Username of the commenter (lowercased)",
                        "type": "string",
                    },
                    "blogPostId": {
                        "description": "Identifier for the blog post to which the comment belongs",
                        "type": "integer",
                    },
                },
                "required": ["id", "content", "username", "blogPostId"],
            },
        },
    },
    "required": ["blogPosts", "comments"],
}


SYSTEM_PROMPT = """You are an AI assistant that answers questions in a friendly manner, based on the given source documents. Here are some rules you always follow:
- Generate human readable output, avoid creating output with gibberish text.
- Generate only the requested output, don't include any other language before or after the requested output.
- Never say thank you, that you are happy to help, that you are an AI agent, etc. Just answer directly.
- Generate professional language typically used in business documents in North America.
- Never generate offensive or foul language.
"""

query_wrapper_prompt = PromptTemplate(
    "[INST]<<SYS>>\n" + SYSTEM_PROMPT + "<</SYS>>\n\n{query_str}[/INST] "
)


def custom_completion_to_prompt(completion: str) -> str:
    return completion_to_prompt(
        completion,
        system_prompt=(
            "You are a Q&A assistant. Your goal is to answer questions as "
            "accurately as possible in the instructions and context provided."
            # "You are a Pandas and python rookie. Generate the python instructions."
        ),
    )


from llama_index import SimpleDirectoryReader, GPTVectorStoreIndex, LLMPredictor, ServiceContext, PromptHelper


def init_index(directory_path, llm):
    # model params
    # max_input_size: maximum size of input text for the model.
    # num_outputs: number of output tokens to generate.
    # max_chunk_overlap: maximum overlap allowed between text chunks.
    # chunk_size_limit: limit on the size of each text chunk.
    max_input_size = 4096
    num_outputs = 512
    max_chunk_overlap = 20
    chunk_size_limit = 600

    # llm predictor with langchain ChatOpenAI
    # ChatOpenAI model is a part of the LangChain library and is used to interact with the GPT-3.5-turbo model provided by OpenAI
    prompt_helper = PromptHelper(max_input_size, num_outputs, max_chunk_overlap, chunk_size_limit=chunk_size_limit)
    # llm_predictor = LLMPredictor(llm=ChatOpenAI(temperature=0.7, model_name="gpt-3.5-turbo", max_tokens=num_outputs))
    llm_predictor = LLMPredictor(llm=llm)

    # read documents from docs folder
    documents = SimpleDirectoryReader(directory_path).load_data()

    # init index with documents data
    # This index is created using the LlamaIndex library. It processes the document content and constructs the index to facilitate efficient querying
    service_context = ServiceContext.from_defaults(llm_predictor=llm_predictor, prompt_helper=prompt_helper)
    index = GPTVectorStoreIndex.from_documents(documents, service_context=service_context)

    # save the created index
    # index.('index.json')

    return index

from llama_index import SimpleDirectoryReader, GPTVectorStoreIndex, LLMPredictor, ServiceContext, PromptHelper

def chatbot(input_text, index):

    # get response for the question
    response = index.query(input_text, response_mode="compact")

    return response.response

model_path = f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin"

if __name__ == '__main__':
    from langchain.embeddings import LlamaCppEmbeddings
    embeddings = LlamaCppEmbeddings(model_path=model_path)
    text = 'This is a test document'
    query_result = embeddings.embed_query(text)
    # print(query_result)
    doc_result = embeddings.embed_documents([text])
    #print(doc_result)
    #exit(0)
    from jsonpath_ng import jsonpath
    from jsonpath_ng.ext import parse

    jexpr = "$.comments[?(@.username=='jerry')].content"
    # Initializing JSON data
    json_data = {'foo': [{'baz': 1}, {'baz': 2}]}

    # Setting up a parser
    jsonpath_expr = parse('foo[*].baz')

    # Setting up a parser
    jsonpath_expr = parse(jexpr)

    # Parsing the values of JSON data
    list_val = [match.value for match in jsonpath_expr.find(json_value)]

    # Printing the parsed values
    print(list_val)
    # exit(0)

    json_schema2 = make_json_schema(json_filename)

    # LLM = Llama(model_path=f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin", n_ctx=2048)
    # llm = LlamaCpp(model_path=model_path, n_ctx=2048, n_gpu_layers=20)

    # service_context = ServiceContext.from_defaults(llm=llm, embed_model="local:BAAI/bge-small-en")
    """
    # create a text prompt
    prompt = "Q: Why are Jupyter notebooks difficult to maintain? A:"

    print('....->>>>')
    # generate a response (takes several seconds)
    output = llm(prompt)

    # display the response
    print(output)
    # print(output["choices"][0]["text"])
    print('....-<<<<<')
    exit(0)
    """

    # df = pd.read_parquet([])
    base_dir = '/Volumes/Samsung_X5/WeFitter/Gymstory'
    df = pd.read_parquet(f'{base_dir}/THAAW-2378_daily_summary.parquet')
    print(df.head())
    # df[['date', 'steps','calories','distance']][:10].to_csv("data/x.csv", sep=";")
    # df.rename(columns={ df.columns[0]: "XX" }, inplace=True)
    print(df.head())
    df[:1000].to_csv("examples/csv/x.csv", index_label='index', sep=';')
    df10 = df[:10]
    # index = PandasIndex(df=df)
    data = make_json(Path('examples/csv/x.csv'), Path(json_filename))
    json_value2 = json.loads(data)
    JsonDataReader = download_loader("JsonDataReader")
    loader = JsonDataReader()
    documents = loader.load_data(data)


    """
    SimpleCSVReader = download_loader("SimpleCSVReader")
    loader = SimpleCSVReader(concat_rows=False)
    documents = loader.load_data(file=Path('data/x.csv'))
    print(documents)
    langchain_documents = [d.to_langchain_format() for d in documents]
    print(langchain_documents)
    """
    # exit(0)
    # Callbacks support token-wise streaming
    callback_manager = CallbackManager([StreamingStdOutCallbackHandler()])
    # Make sure the model path is correct for your system!

    """
    llm = LlamaCpp(
    # llm=Llama(
        model_path=f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin",
        n_gpu_layers=1,
        n_ctx=5000,
        temperature=0.75,
        max_tokens=512,
        top_p=1,
        callback_manager=callback_manager,
        query_wrapper_prompt=query_wrapper_prompt,
        verbose=True,  # Verbose is required to pass to the callback manager
    )
    """
    llm = LlamaCPP(model_path=model_path, temperature=0.1, max_new_tokens=256,
                   context_window=10000, model_kwargs={"n_gpu_layers": 20},
                   completion_to_prompt=custom_completion_to_prompt,
                   messages_to_prompt=messages_to_prompt,
                   verbose=True,)

    """
    import torch
    llm = HuggingFaceLLM(
        context_window=4096,
        max_new_tokens=2048,
        generate_kwargs={"temperature": 0.0, "do_sample": False},
        query_wrapper_prompt=query_wrapper_prompt,
        tokenizer_name=f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin",
        model_name=f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin",
        device_map="auto",
        # change these settings below depending on your GPU
        model_kwargs={"torch_dtype": torch.float16, "load_in_8bit": True},
    )
    """


    # llm = OpenAI(model="gpt-4")
    # define another LLM explicitly

    # llm_predictor = LLMPredictor(llm=llm)
    # service_context = ServiceContext.from_defaults(llm=llm, embed_model="local:BAAI/bge-small-en")
    service_context = ServiceContext.from_defaults(llm=llm)

    print('QE')
    loader = CSVLoader(file_path="examples/csv/x.csv", encoding="utf-8", csv_args={'delimiter': ';'})
    data = loader.load()
    from langchain.vectorstores import FAISS
    qs = "What distance on date 2022-01-30?"
    qs_emb = embeddings.embed_query(qs)
    index = GPTVectorStoreIndex.from_documents(data, embedding=qs_emb, service_context=service_context)
    print(index)
    # set Logging to DEBUG for more detailed outputs
    query_engine = index.as_query_engine()
    response = query_engine.query("What distance on date 2022-01-30?")
    print(response)
    exit(0)

    print(df10)
    calories_burned = df10['calories'][df10['date'] == '2022-01-30']

    # result = eval(distance)
    print(calories_burned)

    query_engine = PandasQueryEngine(service_context=service_context, df=df10, verbose=True, synthesize_response=False)
    qs = 'what distance was travelled on date 2022-01-30?'
    response = query_engine.query(qs)
    exit(0)

    nl_query_engine = JSONQueryEngine(
        json_value=json_value, json_schema=json_schema, service_context=service_context, synthesize_response=True,
    )
    raw_query_engine = JSONQueryEngine(
        json_value=json_value,
        json_schema=json_schema,
        service_context=service_context,
        synthesize_response=False,
    )
    qs = "What comments has Simon been writing?"
    try:
        nl_response = nl_query_engine.query(qs)
    except Exception as e:
        print('EXCEPTION')
        # Catch the exception and raise a more understandable error
        nl_raw_response = raw_query_engine.query(qs)
        # Setting up a parser
        jsonpath_expr = parse(nl_raw_response)
        # Parsing the values of JSON data
        list_val = [match.value for match in jsonpath_expr.find(json_value)]
        print(list_val)
        raise ValueError(
            f"LLM output is wrongly formatted. Error: {str(e)}. "
            # f"Got output: {nl_response}"
        )
    print(nl_response)
    print('Exiting')
    exit(0)
    # documents = SimpleDirectoryReader(MY_DATA_DIR).load_data()
    # documents = SimpleDirectoryReader('data').load_data()

    # index = GPTVectorStoreIndex.from_documents(langchain_documents, service_context=service_context)

    #qe = index.as_query_engine()
    #qe.query('How many steps wer made on January 27, 2022?')
    index = GPTVectorStoreIndex.from_documents(documents, service_context=service_context)
    qe = index.as_query_engine()
    qe.query("""How many calories were burned for source wefitter.google?""")
    exit(0)

    qa_chain = load_qa_chain(llm)
    question = """How many calories were burned in January 2022?"""
    answer = qa_chain.run(input_documents=langchain_documents, question=question)
    exit(0)

    # index = GPTPandasIndex(df=df, service_context=service_context)

    # query_engine = index.as_query_engine()
    # chat_engine = index.as_chat_engine()
    # streaming_response = chat_engine.stream_chat("What did the author do growing up?")
    # for token in streaming_response.response_gen:
    #     print(token, end="")

    """
    df = pd.DataFrame(
        {"city": ["New York", "Islamabad", "Mumbai"], "population": [8804190, 1009832, 12478447]}
    )
    query_engine = PandasQueryEngine(df=df, service_context=service_context, verbose=True)

    print('@@@@@@@@@@@@@@@@@')

    response = query_engine.query(
        "What is the city with the lowest population?",
    )

    print(response)
    print('@@@@@@@@@@@@@@@@@')
    """
    query_engine = index.as_query_engine()

    while True:
        prompt = input("Type prompt...")
        response = query_engine.query(prompt)
        print(response)
    # response = query_engine.query("What did the author do growing up?")
    # print(response)

    exit(0)

    # define prompt configuraiton
    # set maximum input size
    max_input_size = 4096
    # set number of output tokens
    num_output = 256
    # set maximum chunk overlap
    max_chunk_overlap = 20
    prompt_helper = PromptHelper(max_input_size, num_output, max_chunk_overlap)

    # transform context to index format
    service_context = ServiceContext.from_defaults(llm_predictor=llm_predictor, prompt_helper=prompt_helper)
    # service_context = ServiceContext.from_defaults(llm=llm)
    index = GPTVectorStoreIndex.from_documents(documents, service_context=service_context)

    while True:
        prompt = input("Type prompt...")
        response = index.query(prompt)
        print(response)

        # Get the last token usage
        last_token_usage = llm_predictor.last_token_usage
        print(f"last_token_usage={last_token_usage}")
