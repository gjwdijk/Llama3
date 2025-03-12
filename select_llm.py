import os
from enum import Enum
import openai
from langchain_core.language_models import BaseLanguageModel

# --- 1. Llama_cpp (Directe binding, blijft ongewijzigd) ---
from llama_cpp import Llama

# --- 2. LlamaIndex Imports (Vernieuwde v0.10+ structuur) ---
from llama_index.llms.openai import OpenAI
from llama_index.llms.llama_cpp import LlamaCPP
# LLMPredictor is verouderd; in moderne LlamaIndex gebruik je direct het LLM-object zelf.

# --- 3. LangChain Imports (Vernieuwde v0.3+ structuur) ---
from langchain_community.llms import LlamaCpp
from langchain_ollama import OllamaLLM as Ollama  # Moderne vervanger voor de oude Ollama class
from langchain_core.callbacks import CallbackManager, StreamingStdOutCallbackHandler

from prompts import custom_completion_to_prompt, messages_to_prompt, query_wrapper_prompt

MY_LLAMA2_DIR = '/Volumes/SanDisk_ExtremePro_55AF/llama2/'
LLAMA2_MODEL = '13B'

model_path = f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin"

openai.api_key = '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'
os.environ['OPENAI_API_KEY'] = openai.api_key

# class syntax
class LLM_TYPE(Enum):
    OPENAI = 1
    LANGCHAIN = 2
    LLAMAINDEX = 3
    OLLAMA = 4


class myLLM():
    llm = None

    def __init__(self, llm_type, **kwargs):
        super().__init__(**kwargs)
        if llm_type == LLM_TYPE.OPENAI:
            self.llm = OpenAI(model="gpt-4")
        elif llm_type == LLM_TYPE.OLLAMA:
            self.llm = Ollama(model=f"llama2:{LLAMA2_MODEL}")
        elif llm_type == LLM_TYPE.LANGCHAIN:
            # Callbacks support token-wise streaming
            callback_manager = CallbackManager([StreamingStdOutCallbackHandler()])

            self.llm = LlamaCpp(
                model_path=f"{MY_LLAMA2_DIR}llama.cpp/models/{LLAMA2_MODEL}/ggml-model-q4_0.bin",
                n_gpu_layers=20,
                n_ctx=10000,
                temperature=0.1,
                max_tokens=4096,
                top_p=1,
                #callback_manager=callback_manager,
                #query_wrapper_prompt=query_wrapper_prompt,
                # verbose=True,  # Verbose is required to pass to the callback manager
            )
        elif llm_type == LLM_TYPE.LLAMAINDEX:
            self.llm = LlamaCPP(model_path=model_path, temperature=0.1, max_new_tokens=10000,
                           context_window=25000, model_kwargs={"n_gpu_layers": 20},
                           completion_to_prompt=custom_completion_to_prompt,
                           messages_to_prompt=messages_to_prompt,
                           verbose=True, )

        # self.llm_predictor = LLMPredictor(llm=self.llm, query_wrapper_prompt=query_wrapper_prompt)

