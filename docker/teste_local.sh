#!/usr/bin/env bash
# Testa a pasta scripts/ sozinha num contêiner CUDA 12.4, com um modelo pequeno.
#
#   bash docker/teste_local.sh                      # ENSAIO com Qwen3-0.6B, variantes A e D
#   MODELO=Qwen/Qwen3-1.7B VARIANTES="A B C D" bash docker/teste_local.sh
#
# Reproduz o cluster no que dá para reproduzir numa máquina local:
# - só o conteúdo de scripts/ entra na imagem (o .env é montado, só leitura);
# - o run.sh instala o ambiente dentro do contêiner, com DRIVER_NVIDIA=550 para
#   escolher os pacotes +cu129 do cluster mesmo que o driver local seja mais novo.
# O driver continua sendo o da máquina local: um pacote compilado para CUDA 13
# funcionaria aqui e falharia no cluster (o 02_teste_rapido.py confere a versão).
#
# A configuração usada é a configs/rl.yaml com menos memória da GPU para a
# avaliação (UTIL_AVALIACAO), para caber numa GPU pequena. O .venv, os pesos e o
# cache do Hugging Face ficam em volumes do Docker (rodar de novo não reinstala;
# ler pesos de uma pasta do Windows montada no contêiner é muito lento); os
# resultados, os treinos e a calibração ficam em docker/saida/ (apague
# docker/saida/rl_gpu_pequena.calibrado.yaml para calibrar de novo).
set -euo pipefail
cd "$(dirname "$0")/.."
raiz=$(pwd -W 2>/dev/null || pwd)   # no Git Bash do Windows, o docker quer C:/...
export MSYS_NO_PATHCONV=1           # e o Git Bash não deve reescrever os caminhos do contêiner

IMAGEM=${IMAGEM:-rl-enem-teste:cuda12.4}
NOME=${NOME:-rl-enem-teste}
MODELO=${MODELO:-Qwen/Qwen3-0.6B}
VARIANTES=${VARIANTES:-"A D"}
UTIL_AVALIACAO=${UTIL_AVALIACAO:-0.70}

if [[ ! -f scripts/.env ]]; then
  echo "Falta scripts/.env (cp scripts/.env.example scripts/.env e preencha HF_TOKEN)." >&2
  exit 1
fi

docker build -f docker/Dockerfile -t "$IMAGEM" scripts
mkdir -p docker/saida
docker rm -f "$NOME" >/dev/null 2>&1 || true

dir=/root/rl_enem
docker run --gpus all --name "$NOME" --shm-size 4g \
  -v "$raiz/scripts/.env:$dir/.env:ro" \
  -v "$raiz/docker/saida:$dir/saida" \
  -v rl_enem_venv:$dir/.venv \
  -v rl_enem_hf:/root/.cache/huggingface \
  -v rl_enem_modelos:$dir/modelos \
  -e DRIVER_NVIDIA=550 \
  -e ENSAIO=1 \
  -e VARIANTES="$VARIANTES" -e PULAR="${PULAR:-}" \
  -e MODELO="$MODELO" -e MODELO_REVISAO= \
  -e RESULTADOS_DIR=saida/resultados -e TREINOS_DIR=saida/treinos \
  -e CONFIG=saida/rl_gpu_pequena.yaml \
  -e UTIL_AVALIACAO="$UTIL_AVALIACAO" \
  "$IMAGEM" bash -c '
    sed "s/gpu_memory_utilization: 0.90/gpu_memory_utilization: $UTIL_AVALIACAO/" configs/rl.yaml \
      > saida/rl_gpu_pequena.yaml
    bash run.sh; code=$?
    mkdir -p saida && cp -r logs saida/ 2>/dev/null
    exit $code'
