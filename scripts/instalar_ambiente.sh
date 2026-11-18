#!/usr/bin/env bash
# Cria o ambiente de treino/avaliação na máquina com GPU (Linux x86_64).
#
#   bash instalar_ambiente.sh                    # cria .venv (nesta pasta) com Python 3.12
#   PYTHON=python3.12 VENV=/outro/lugar/.venv bash instalar_ambiente.sh
#
# Não depende do resto do repositório: basta a pasta scripts/.
#
# A TRL 1.18.1 aceita vLLM >=0.23,<0.34. O vLLM do PyPI (0.33) é compilado para
# CUDA 13 e exige driver NVIDIA >= 580. Com driver mais antigo (CUDA 12.x, como
# 12.4 / driver 550), usa-se o vLLM 0.32.0 compilado para CUDA 12.9, publicado
# nas releases do vLLM, com o PyTorch 2.13.0+cu129 que ele exige. Binários CUDA
# 12.9 rodam em driver de CUDA 12.x (>= 525) pela compatibilidade de versão
# menor da CUDA; o 02_teste_rapido.py confere se a GPU funciona.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3.12}
VENV=${VENV:-.venv}

driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
major=${driver%%.*}
echo "Driver NVIDIA: $driver"
if (( major >= 580 )); then
  torch_spec="torch==2.14.0"
  torch_index="https://download.pytorch.org/whl/cu130"
  vllm_spec="vllm==0.33.0"
elif (( major >= 525 )); then
  torch_spec="torch==2.13.0+cu129"
  torch_index="https://download.pytorch.org/whl/cu129"
  vllm_spec="vllm @ https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
else
  echo "Driver $driver é antigo demais para CUDA 12.9; atualize o driver." >&2
  exit 1
fi
echo "Usando $torch_spec e $vllm_spec"

"$PYTHON" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
# tudo num só comando, para o resolvedor respeitar as versões fixadas pelo vLLM
python -m pip install --extra-index-url "$torch_index" \
  "$torch_spec" "$vllm_spec" "trl==1.18.1" "peft>=0.17" -r requirements.txt

python - <<'EOF'
import torch, vllm, trl, peft, transformers
print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPU ok:", torch.cuda.is_available())
print("vllm", vllm.__version__, "| trl", trl.__version__, "| peft", peft.__version__,
      "| transformers", transformers.__version__)
EOF
echo "Ambiente pronto. Ative com: source $(cd "$VENV" && pwd)/bin/activate"
