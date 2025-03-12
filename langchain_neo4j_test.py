import my_openai
from langchain_ollama import ChatOllama
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_core.prompts import PromptTemplate
from select_llm import myLLM, LLM_TYPE

if __name__ == '__main__':

    graph = Neo4jGraph(
        url="bolt://localhost:7689", username="neo4j", password="pleaseletmein"
    )

    graph.query(
        """
        MATCH(m: Profile) RETURN count(*) as NumberOfProfiles
        """
    )

    graph.refresh_schema()

    print(graph.schema)
    print('--------------')

    CYPHER_GENERATION_TEMPLATE = """Task:Generate Cypher statement to query a graph database.
    Instructions:
    Use only the provided relationship types and properties in the schema.
    Do not use any other relationship types or properties that are not provided.
    Schema:
    {schema}
    Note: Do not include any explanations or apologies in your responses.
    Do not respond to any questions that might ask anything else than for you to construct a Cypher statement.
    Do not include any text except the generated Cypher statement.
    Examples: Here are a few examples of generated Cypher statements for particular questions:
    # How many profiles are there?
    MATCH (m:Profile) RETURN count(*) AS numberOfProfiles

    The question is:
    {question}"""

    CYPHER_GENERATION_PROMPT = PromptTemplate(
        input_variables=["schema", "question"], template=CYPHER_GENERATION_TEMPLATE
    )

    my_llm = myLLM(LLM_TYPE.OLLAMA)
    # llm = ChatOpenAI(temperature=0)
    llm = ChatOllama(model="llama3", temperature=0)
    llmx= my_llm.llm

    chain = GraphCypherQAChain.from_llm(
        llm,
        graph=graph,
        verbose=True,
        cypher_prompt=CYPHER_GENERATION_PROMPT,
        allow_dangerous_requests=True
    )

    # chain.run("How many profiles have a wearable connection with Oura")
    chain.invoke("Welke profielen hebben een connectie met Oura")
