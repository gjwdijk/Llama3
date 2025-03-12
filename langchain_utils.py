from typing import List

from langchain.sql_database import SQLDatabase


def connect_db(tables: List = None) -> SQLDatabase:
    if tables is None:
        tables = []
    db_user = "wefitter"
    db_password = "Fr3nsp"  # Enter you password database password here
    db_host = "127.0.0.1"
    db_name = "wefitter"  # name of the database
    db_port = "3306"  # specify your port here
    connection_uri = f"mysql+pymysql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
    db = SQLDatabase.from_uri(connection_uri, include_tables=tables)
    return db

