"""Aprendizado por reforço (GRPO) e avaliação do Qwen3-14B no dataset RL ENEM.

Código compartilhado pelos scripts de ``scripts/``: configuração (``.env`` e
``configs/rl.yaml``), leitura das partições, montagem do prompt, leitura da
resposta do modelo, recompensas, métricas e relatórios.

O prompt e a leitura da resposta são os mesmos na avaliação e no treino, para
que a acurácia medida seja a mesma que a recompensa otimiza.
"""
