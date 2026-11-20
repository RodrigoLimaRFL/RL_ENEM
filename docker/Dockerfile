# Imagem de teste: só o conteúdo de scripts/, numa base CUDA 12.4 (como o cluster).
#
# Não instala nada do PyTorch/vLLM na construção: o run.sh chama o
# instalar_ambiente.sh dentro do contêiner, como no cluster, para testar o mesmo
# caminho. Construção e execução: docker/teste_local.sh.
FROM nvidia/cuda:12.4.1-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHON=python3.13

# Python 3.13 como no cluster; gcc e os cabeçalhos do Python para o Triton compilar os kernels
RUN apt-get update \
 && apt-get install -y --no-install-recommends software-properties-common gpg-agent ca-certificates \
 && add-apt-repository -y ppa:deadsnakes/ppa \
 && apt-get update \
 && apt-get install -y --no-install-recommends python3.13 python3.13-venv python3.13-dev build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /root/rl_enem
COPY . .

CMD ["bash", "run.sh"]
