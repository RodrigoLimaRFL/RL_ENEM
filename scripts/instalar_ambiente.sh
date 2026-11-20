#!/usr/bin/env bash
# Cria o ambiente de treino/avaliação na máquina com GPU (Linux x86_64).
#
#   bash instalar_ambiente.sh                    # cria .venv (nesta pasta) com Python 3.12
#   PYTHON=python3.12 VENV=/outro/lugar/.venv bash instalar_ambiente.sh
#   DRIVER_NVIDIA=550 bash instalar_ambiente.sh  # instala como se o driver fosse o 550
#
# Não depende do resto do repositório: basta a pasta scripts/.
#
# A TRL 1.18.1 aceita vLLM >=0.23,<0.34. O vLLM do PyPI (0.33) é compilado para
# CUDA 13 e exige driver NVIDIA >= 580. Com driver mais antigo (CUDA 12.x, como
# 12.4 / driver 550), usa-se o vLLM 0.32.0 compilado para CUDA 12.9, publicado
# nas releases do vLLM, com o PyTorch 2.13.0+cu129 que ele exige. Binários CUDA
# 12.9 rodam em driver de CUDA 12.x (>= 525) pela compatibilidade de versão
# menor da CUDA; o 02_teste_rapido.py confere se a GPU funciona.
#
# Os outros pacotes da família do PyTorch que o vLLM puxa (torchvision,
# torchaudio, torchcodec) também precisam da versão +cu129: sem fixar, o pip
# escolhe a versão mais nova do PyPI, compilada para CUDA 13 (foi o que
# aconteceu com o torchcodec 0.17.0, que não carrega com driver 550).
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3.12}
VENV=${VENV:-.venv}

# DRIVER_NVIDIA=550 força a escolha dos pacotes (para testar o caminho de CUDA 12 noutra máquina)
driver=${DRIVER_NVIDIA:-$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)}
major=${driver%%.*}
echo "Driver NVIDIA: $driver"
if (( major >= 580 )); then
  torch_index="https://download.pytorch.org/whl/cu130"
  specs=("torch==2.14.0" "vllm==0.33.0")
elif (( major >= 525 )); then
  torch_index="https://download.pytorch.org/whl/cu129"
  # versões exigidas pelo vLLM 0.32.0 (torchvision==0.28.0, torchaudio==2.11.0, torchcodec>=0.14)
  specs=("torch==2.13.0+cu129" "torchvision==0.28.0+cu129" "torchaudio==2.11.0+cu129"
         "torchcodec==0.16.0+cu129"
         "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl")
else
  echo "Driver $driver é antigo demais para CUDA 12.9; atualize o driver." >&2
  exit 1
fi
echo "Usando: ${specs[*]}"

"$PYTHON" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
# tudo num só comando, para o resolvedor respeitar as versões fixadas pelo vLLM
python -m pip install --extra-index-url "$torch_index" \
  "${specs[@]}" "trl==1.18.1" "peft>=0.17" -r requirements.txt

# importa o que os scripts usam de fato: "import vllm" sozinho não carrega o
# motor, e um pacote para a CUDA errada só falha em "from vllm import LLM"
python - <<'EOF'
import importlib.metadata as md

import torch
from vllm import LLM  # noqa: F401
import peft, transformers, trl  # noqa: F401

print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPU ok:", torch.cuda.is_available())
print(" | ".join(f"{p} {md.version(p)}" for p in ("vllm", "torchcodec", "torchvision", "torchaudio",
                                                  "trl", "peft", "transformers")))
EOF
# o run.sh só pula a instalação com esta marca: um .venv de instalação incompleta é refeito
date > "$VENV/.instalado"
echo "Ambiente pronto. Ative com: source $(cd "$VENV" && pwd)/bin/activate"
