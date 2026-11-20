"""Aprendizado por reforço (GRPO) e avaliação do Qwen3-14B no dataset RL ENEM.

Código compartilhado pelos scripts de ``scripts/``: configuração (``.env`` e
``configs/rl.yaml``), leitura das partições, montagem do prompt, leitura da
resposta do modelo, recompensas, métricas e relatórios.

O prompt e a leitura da resposta são os mesmos na avaliação e no treino, para
que a acurácia medida seja a mesma que a recompensa otimiza.
"""

import os

# O amostrador top-k/top-p do FlashInfer (padrão do vLLM 0.32) é compilado com o
# nvcc no primeiro uso: sem o CUDA Toolkit (ou com um anterior ao 12.8) o motor
# do vLLM não abre. O amostrador em PyTorch do vLLM não compila nada. Vale para
# os processos filhos do vLLM, inclusive o aberto pela TRL no treino; defina
# VLLM_USE_FLASHINFER_SAMPLER=1 para usar o FlashInfer se o servidor tiver o nvcc.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
