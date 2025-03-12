import datetime
import json
import os

import pandas as pd
import streamlit as st
import csv

from sqlalchemy import create_engine, MetaData, Table, Column, String, Integer, Date, select, column, inspect

engine = create_engine("sqlite:///:memory:")
# metadata_obj = MetaData(bind=engine)
metadata = MetaData()

from langchain.document_loaders import CSVLoader, UnstructuredCSVLoader
from langchain.docstore.document import Document as lcDocument

from llama_index import SimpleDirectoryReader
from llama_index import (
    ServiceContext,
    StorageContext,
)
from llama_index import Document as liDocument
from llama_index.data_structs import Node as liNode
from llama_index import download_loader

base_dir = '/Volumes/Samsung_X5/WeFitter/Gymstory'
parquet_filename = f'{base_dir}/THAAW-2378_daily_summary.parquet'
output_dir = 'examples/csv'

field_names = ['date', 'steps', 'calories', 'distance']
strava = 'weconnect.strava'



def generate_data():
    df = pd.read_parquet(parquet_filename)
    df = df[df['source'] == strava]
    print(df.head())
    chunk_size = 50
    n_chunks = 2

    [df[n * chunk_size:(n + 1) * chunk_size][field_names].replace(r'\s+', '1', regex=True).
         astype({'date': datetime.date, 'steps': 'int32', 'calories': 'int32', 'distance': 'int32', }).
         to_csv(f'{output_dir}/x-{n}.csv', index_label='index', sep=',')
     for n in range(0, n_chunks)]

    # create city SQL table
    table_name = "daily_summaries"
    df[:20][field_names].replace(r'\s+', '1', regex=True).to_sql(
        table_name,
        con=engine,
        if_exists='replace',
        index=False,
        dtype={'date': Date, 'steps': Integer, 'calories': Integer, 'distance': Integer, }
    )

    from sqlalchemy.sql import text
    with engine.connect() as con:
        qs = text("""SELECT * FROM daily_summaries""")
        x = con.execute(qs).fetchall()

def generate_json():
    from utils import make_json, make_json_schema
    json_value = make_json(f'{output_dir}/x-0.csv', 'examples/json/x-0.json')
    json_schema = make_json_schema('examples/json/x-0.json')
    return json_value, json_schema


def load_li_documents() -> [liDocument]:
    documents = SimpleDirectoryReader(f'{output_dir}').load_data()
    # initialize service context (set chunk size)
    service_context = ServiceContext.from_defaults(chunk_size=100)
    nodes = service_context.node_parser.get_nodes_from_documents(documents)
    return documents, nodes


def load_li_documents_dict() -> [liDocument]:
    documents, nodes = [], []
    files = os.listdir(f'{output_dir}')
    for fn in files:
        with open(f'{output_dir}/{fn}', encoding='utf-8') as csvf:
            csvReader = csv.DictReader(csvf)
            row_number = 0
            for row in csvReader:
                text = ''
                for k, v in row.items():
                    text += f'{k}:{v}|'
                documents.append(
                    liDocument(text=text[:-1],
                               metadata={'row': f'{len(documents)}',
                                         'date': f'{row.get("date")}'},
                               metadata_seperator="|",
                               metadata_template="{key}=>{value}",
                               text_template="Metadata: {metadata_str}\n-----\nContent: {content}",
                               ))
                nodes.append(
                    liNode(text=text[:-1],
                               metadata={'row': f'{len(documents)}',
                                         'date': f'{row.get("date")}'},
                               metadata_seperator="|",
                               metadata_template="{key}=>{value}",
                               text_template="Metadata: {metadata_str}\n-----\nContent: {content}",
                               ))

        # Define node relationships
        """
        from llama_index.schema import NodeRelationship, RelatedNodeInfo
        n_nodes = len(nodes)
        for index in range(0, n_nodes):
            nodes[index].relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id=nodes[index+1].node_id) \
                if index < n_nodes -1 else RelatedNodeInfo(node_id='')
            nodes[index].relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id=nodes[index-1].node_id) \
                if index > 0 else RelatedNodeInfo(node_id='')
        """

    return documents, nodes


def load_lc_documents() -> [lcDocument]:
    loader = CSVLoader(file_path=f'{output_dir}/x-0.csv', encoding="utf-8", csv_args={
        'delimiter': ',',  'fieldnames': ['index'] +field_names} )

    data = loader.load()
    # st.write(data)
    return data


"""
    json2 = make_json(Path('examples/csv/x.csv'), Path(json_filename))
    json_schema2 = make_json_schema(json_filename)
    json_value2 = json.loads(json2)
    #JsonDataReader = download_loader("JsonDataReader")
    #loader = JsonDataReader()
    #documents = loader.load_data(data)
"""

"""
    SimpleCSVReader = download_loader("SimpleCSVReader")
    loader = SimpleCSVReader(concat_rows=False)
    documents = loader.load_data(file=Path('data/x.csv'))
    print(documents)
    langchain_documents = [d.to_langchain_format() for d in documents]
    print(langchain_documents)
"""

"""
    SimpleCSVReader = download_loader("SimpleCSVReader")
    loader = SimpleCSVReader()
    documents = loader.load_data(file=Path('examples/csv/x.csv'))
"""

"""
    loader = CSVLoader(file_path='examples/csv/x-0.csv', encoding="utf-8", csv_args={
        'delimiter': ','})
    data = loader.load()
"""


