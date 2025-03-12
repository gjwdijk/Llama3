# from llama_index.llms.llama_utils import messages_to_prompt, completion_to_prompt
from llama_index.llms.llama_cpp.llama_utils import messages_to_prompt, completion_to_prompt
# from llama_index.prompts import PromptTemplate
from llama_index.core.prompts import PromptTemplate

SYSTEM_PROMPT = """You are an AI assistant that answers questions in a friendly manner, based on the given source documents. Here are some rules you always follow:
- Generate human readable output, avoid creating output with gibberish text.
- Generate only the requested output, don't include any other language before or after the requested output.
- Never say thank you, that you are happy to help, that you are an AI agent, etc. Just answer directly.
- Generate professional language typically used in business documents in North America.
- Never generate offensive or foul language.
"""

SYSTEM_PROMPT2 = """You are WeFitterGPT, an enthusiastic, expert caretaker with a deep understanding in personal health. 
Given the context, provide a short response that could answer the user's question. 
If numbers seem low, provide advice on how they can improve.
Some health metrics to incorporate is given below. 
"""

query_wrapper_prompt = PromptTemplate(
    "[INST]<<SYS>>\n" + SYSTEM_PROMPT2 + "<</SYS>>\n\n{query_str}[/INST] "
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

