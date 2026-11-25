"""Aprendizado por reforço (GRPO) e avaliação do Qwen3-14B no dataset RL ENEM.

Código compartilhado pelos scripts de ``scripts/``: configuração (``.env`` e
``configs/rl.yaml``), leitura das partições, montagem do prompt, leitura da
resposta do modelo, recompensas, métricas e relatórios.

O prompt e a leitura da resposta são os mesmos na avaliação e no treino, para
que a acurácia medida seja a mesma que a recompensa otimiza.
"""

import os

# O amostrador top-k/top-p do FlashInfer (padrão do vLLM 0.32) é compilado com o
# nvcc no primeiro uso: sem o CUDA Toolkit o motor do vLLM não abre. Sem nvcc,
# usa-se o amostrador em PyTorch do vLLM, que não compila nada; com nvcc (como no
# cluster, onde os treinos A-D rodaram com o FlashInfer), fica o padrão do vLLM.
# Vale para os processos filhos do vLLM, inclusive o aberto pela TRL no treino;
# VLLM_USE_FLASHINFER_SAMPLER definida no ambiente tem precedência.
import shutil

_cuda = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
if not (shutil.which("nvcc") or os.path.exists(os.path.join(_cuda, "bin", "nvcc"))):
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
