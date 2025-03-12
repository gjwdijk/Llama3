## Llama2

# Download llama2 files, build and run locally

https://medium.com/@karankakwani/build-and-run-llama2-llm-locally-a3b393c1570e

# Download and run Ollama / llama3

ollama run llama3

# Project setup

```
python3.11 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r /Volumes/SanDisk_ExtremePro_55AF/llama2/llama.cpp/requirements.txt
pip install llama-index
pip install llama-cpp-python
pip install transformers
pip install torch
pip install pyarrow
pip install fastparquet
.... and maybe a few others
```

For MacOS M1/2 use conda 
```
conda env create -n llama2 --file environment.yml
conda activate llama2
[OPTIONAL]
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh
bash Miniforge3-MacOSX-arm64.sh
[\OPTIONAL]
CMAKE_ARGS="-DCMAKE_OSX_ARCHITECTURES=arm64 -DLLAMA_METAL=on" FORCE_CMAKE=1 pip install --upgrade --verbose --force-reinstall --no-cache-dir llama-cpp-python
pip install llama-index
pip install pymysql
```

