# Passo a passo: avaliação e treino na GPU

Guia para rodar os scripts desta pasta na máquina com a H100: da instalação à
comparação dos modelos treinados com a linha de base.

**A pasta `scripts/` é autossuficiente:** basta copiá-la para a máquina de
treino, sem o resto do repositório. Ela traz o código (`enem_rl/`), os
hiperparâmetros (`configs/rl.yaml`), o modelo do `.env` e a lista de
dependências. O `.env`, o ambiente (`.venv/`) e todas as saídas (`modelos/`,
`resultados/`, `treinos/`, `logs/`) ficam dentro dela. Os comandos abaixo
partem desta pasta:

```bash
scp -r scripts usuario@servidor:~/rl_enem     # da sua máquina (ou rsync -a)
ssh usuario@servidor
cd ~/rl_enem
```

```
instalar_ambiente.sh ─► 01_baixar_modelo ─► 02_teste_rapido ─► 03_avaliar (base)
                                                    │
                     ┌──────────────────────────────┘
                     ▼
             04_treinar (A, B, C, D) ─► 03_avaliar checkpoints ─► 03_avaliar (melhor
                                                                  checkpoint) ─► 03_avaliar comparar
```

A GPU é uma só: rode **um script de cada vez**. Avaliar enquanto um treino
roda faz os dois disputarem a memória e um deles cai.

### Tudo de uma vez: `run.sh`

Depois de copiar a pasta e preencher o `.env` (seções 1 e 3), o `run.sh`
roda o fluxo inteiro, na ordem, e **para no primeiro erro**, dizendo em que
etapa e qual registro olhar:

```bash
tmux new -s rl
cp .env.example .env      # e preencha HF_TOKEN
ENSAIO=1 bash run.sh      # primeiro o fluxo com poucas questões e passos
bash run.sh               # depois o experimento completo (dias)
```

Faz a instalação (se o `.venv` não tiver a marca `.venv/.instalado`, gravada
no fim de uma instalação bem-sucedida), o download, a calibração, a linha
de base, a escolha da temperatura e das questões de treino que dão sinal
(seção 7) e, para cada variante, o treino (em `treinos/grpo_sel_<variante>`), a escolha do checkpoint pela
validação, a avaliação desse checkpoint e a comparação com a base. Os
registros de cada etapa ficam em `logs/<data>/<etapa>.log`.

Depois de uma falha, corrija e rode o mesmo comando de novo: as etapas já
concluídas são puladas, e um treino interrompido continua do último
checkpoint. Para refazer uma etapa, apague a saída dela (por exemplo
`resultados/base/` ou `configs/rl.calibrado.yaml`).

| Variável    | Efeito                                                                  | Exemplo                       |
| ----------- | ----------------------------------------------------------------------- | ----------------------------- |
| `ENSAIO`    | `1`: 10 questões e 2 amostras na avaliação, 3 passos de treino; saídas com o prefixo `ensaio_` (a calibração é a completa) | `ENSAIO=1 bash run.sh` |
| `VARIANTES` | quais variantes treinar, na ordem                                       | `VARIANTES="A D" bash run.sh` |
| `SELECAO`   | `1` (padrão): treina só nas questões que dão sinal, na temperatura escolhida; `0`: todas as questões, temperatura do YAML | `SELECAO=0 bash run.sh` |
| `PULAR`     | etapas a pular: `instalar`, `baixar`, `calibrar`, `base`, `temperaturas`, `dificuldade`, `treino_X`, `checkpoints_X`, `avaliar_X`, `comparar_X` | `PULAR="baixar" bash run.sh` |

Antes do experimento completo, leia o relatório da calibração
(`resultados/teste_rapido/relatorio.md`, seção 5). Se a acurácia ou o
formato estiverem estranhos, pare (`Ctrl+C`) antes dos treinos. As seções
abaixo descrevem cada etapa, para rodar ou investigar uma por vez.

## 1. Pré-requisitos

| Item        | Necessário                                                                    |
| ----------- | ----------------------------------------------------------------------------- |
| GPU         | NVIDIA H100 80 GB (driver de CUDA 12.x ou 13.x)                               |
| Sistema     | Linux x86_64 com Python 3.12 (`python3.12`)                                   |
| Disco       | ~35 GB para o modelo e o ambiente, mais alguns GB por treino (checkpoints)    |
| Conta       | Token do Hugging Face com leitura no dataset privado `RodrigoLimaRFL/rl-enem` |
| Arquivos    | a pasta `scripts/` deste repositório, copiada para o servidor                 |

Para sessões longas, trabalhe dentro do `tmux` (ou `screen`), assim um treino
não morre se a conexão SSH cair:

```bash
tmux new -s rl          # cria a sessão; Ctrl+b e depois d para sair sem encerrar
tmux attach -t rl       # volta para a sessão
```

## 2. Instalar o ambiente

```bash
bash instalar_ambiente.sh
source .venv/bin/activate
```

O script lê a versão do driver (`nvidia-smi`) e escolhe a combinação de
PyTorch e vLLM compatível:

| Driver                           | PyTorch        | vLLM                              |
| -------------------------------- | -------------- | --------------------------------- |
| >= 580 (CUDA 13)                 | 2.14.0 (cu130) | 0.33.0 do PyPI                    |
| 525 a 579 (CUDA 12.x, ex.: 12.4) | 2.13.0+cu129   | 0.32.0+cu129 das releases do vLLM |

Em seguida instala TRL 1.18.1, PEFT e as dependências de `requirements.txt`,
e no fim imprime as versões e se o PyTorch enxerga a GPU (`GPU ok: True`).
Outro Python ou outra pasta para o ambiente:
`PYTHON=python3.12 VENV=/caminho/.venv bash instalar_ambiente.sh`. Para
escolher os pacotes como se o driver fosse outro (por exemplo, testar numa
máquina com driver novo o que o cluster vai instalar):
`DRIVER_NVIDIA=550 bash instalar_ambiente.sh`.

Em toda sessão nova, ative o ambiente antes de rodar qualquer script:
`source .venv/bin/activate`.

## 3. Configurar o `.env`

```bash
cp .env.example .env
nano .env               # ou outro editor
```

Preencha pelo menos o `HF_TOKEN`. As demais variáveis já vêm com valores
que funcionam. Caminhos relativos são relativos a esta pasta, de onde quer
que os scripts sejam chamados; use caminhos absolutos para pôr os pesos ou os
checkpoints em outro disco (ex.: `MODELOS_DIR=/scratch/modelos`).

| Variável                         | Para que serve                                                                              | Padrão                            |
| -------------------------------- | ------------------------------------------------------------------------------------------- | --------------------------------- |
| `HF_TOKEN`                       | baixar o dataset privado                                                                    | — (obrigatório)                   |
| `MODELO`, `MODELO_REVISAO`       | modelo-base e o commit fixo no Hub                                                          | Qwen/Qwen3-14B, commit `40c0698…` |
| `DATASET`, `DATASET_REVISAO`     | dataset no Hub (ou pasta local) e, opcional, o commit fixo; vazio usa a versão mais recente | RodrigoLimaRFL/rl-enem            |
| `MODELOS_DIR`                    | onde ficam os pesos                                                                         | `modelos/`                        |
| `RESULTADOS_DIR`                 | saídas da avaliação                                                                         | `resultados/`                     |
| `TREINOS_DIR`                    | checkpoints e adaptadores                                                                   | `treinos/`                        |
| `CONFIG`                         | hiperparâmetros                                                                             | `configs/rl.yaml`                 |
| `HF_HOME`                        | cache do Hugging Face em outro disco (opcional)                                             | `~/.cache/huggingface`            |
| `WANDB_API_KEY`, `WANDB_PROJECT` | acompanhar o treino online (opcional; use `report_to: wandb` no YAML)                       | —                                 |

O `.env` não vai para o git. Cada avaliação e cada treino registram o commit
do modelo e do dataset de fato usados (`modelo_commit`, `dataset_commit`),
mesmo com `MODELO_REVISAO`/`DATASET_REVISAO` vazios. Se for republicar o
dataset no meio dos experimentos, fixe antes o `DATASET_REVISAO` com o commit
atual, para que a linha de base e as variantes usem os mesmos dados.

## 4. Baixar o modelo e o dataset

```bash
python 01_baixar_modelo.py
```

Baixa o Qwen3-14B (~30 GB) para `modelos/Qwen__Qwen3-14B/` e as quatro
partições do dataset para o cache, e mostra quantas questões há em cada uma
(1.593 / 189 / 270 / 82). Se interromper, rode de novo: só baixa o que falta.

## 5. Teste rápido e calibração (~1 h)

```bash
python 02_teste_rapido.py
```

Faz, nesta ordem:

1. confere versões, GPU e driver (para aqui se a CUDA do PyTorch não bater com o driver);
2. mede o prompt mais longo de cada partição;
3. valida o `GRPOConfig` e o `LoraConfig` do YAML e gera respostas para 32
   questões do treino e 16 da validação (4 por questão, até 16.384 tokens);
4. escolhe o limite de tokens: o menor que corta no máximo 5% das respostas
   no treino (até 8.192) e 1% na avaliação;
5. calibra a memória: 2 passos de treino de verdade por tentativa, com as
   respostas forçadas ao limite, do ajuste mais rápido ao mais conservador.
   Se nada couber, reduz o limite de tokens um degrau e tenta de novo.

O resultado vai para `configs/rl.calibrado.yaml`, que o `03_avaliar.py` e o
`04_treinar.py` aplicam sozinhos por cima de `configs/rl.yaml` (eles avisam
"Usando a calibração de ..."). **Leia o relatório**
`resultados/teste_rapido/relatorio.md`:

- **Geração:** acurácia, formato correto e idioma do raciocínio nas respostas
  de teste, e duas respostas impressas por inteiro. Se a acurácia estiver
  perto de 20% ou o formato correto perto de 0%, o prompt ou a leitura da
  resposta têm problema: pare e investigue antes de treinar.
- **Truncamento:** que fração das respostas seria cortada em cada limite.
- **Tentativas de memória:** qual ajuste coube, o pico de memória e os
  segundos por passo.
- **Estimativa de duração** de um treino: use-a para planejar quantas
  variantes cabem no prazo.

Variações úteis:

```bash
python 02_teste_rapido.py --sem-memoria       # só ambiente e tamanho (~10 min)
python 02_teste_rapido.py --nao-gravar        # mede sem mudar a calibração
python 02_teste_rapido.py --max-treino 6144   # limite de tokens do treino mais baixo
```

Para voltar aos valores do `rl.yaml`, apague `configs/rl.calibrado.yaml`.
Rode a calibração de novo se trocar de GPU, de versão das bibliotecas ou de
hiperparâmetros que mexem na memória (rank da LoRA, `num_generations`).

## 6. Linha de base: o modelo sem treino

```bash
python 03_avaliar.py avaliar --nome base
```

Gera 8 respostas por questão na validação, no teste e no teste limpo e grava
em `resultados/base/`. Antes da rodada completa, dá para conferir o fluxo com
poucas questões:

```bash
python 03_avaliar.py avaliar --nome ensaio --limite 10 --amostras 2
```

A seção 9 descreve o que sai em cada pasta.

## 7. Treinar

Uma variante de recompensa por vez (proposta, Seção 3.5):

| Variante | Recompensa                                  |
| -------- | ------------------------------------------- |
| A        | 1 se acerta o gabarito, 0 se erra           |
| B        | A + bônus pelo formato `Resposta: X`        |
| C        | B − penalidade para respostas longas        |
| D        | C + bônus se o raciocínio está em português |

Primeiro um ensaio curto, para ver se o treino roda até o fim:

```bash
python 04_treinar.py --variante A --nome ensaio_A --max-passos 3 --limite 24
```

Depois o treino de verdade, em segundo plano e com registro em arquivo:

```bash
mkdir -p logs
python 04_treinar.py --variante A 2>&1 | tee logs/treino_A.log
```

(dentro do `tmux`; fora dele, use
`nohup python 04_treinar.py --variante A > logs/treino_A.log 2>&1 &`).

Repita para B, C e D. O treino usa as 1.593 questões do treino com 2 épocas
(cada uma com as questões em outra ordem e as alternativas embaralhadas de
outro jeito; uma época termina antes de a outra começar), 8 questões × 8
respostas por passo, e salva um checkpoint a cada 25 passos em
`treinos/grpo_<variante>/`. O contexto do vLLM (`vllm_max_model_length`) é
aumentado sozinho se o prompt mais longo mais o limite de tokens não couber.

Acompanhar:

- **No terminal:** a TRL imprime a cada passo a recompensa média de cada parcela
  (`rewards/acerto/mean`, `rewards/formato/mean`, ...), o tamanho médio das
  respostas e a fração truncada.
- **Ao terminar** (ou se cair), `treinos/grpo_<variante>/curvas_treino.png` mostra
  essas curvas e `historico.jsonl` tem os números.
- **Sinal de problema:** `frac_reward_zero_std` perto de 1 por muito tempo. Quer dizer
  que em quase todo grupo as 8 respostas acertam (ou erram) juntas, e o GRPO não aprende.

### Treinar só nas questões que dão sinal: `05_selecionar.py`

No primeiro treino, 79% dos grupos acertaram as 8 respostas e 6,5% erraram as
8: só 14% deram gradiente. Por isso o `run.sh` (com `SELECAO=1`, o padrão)
mede a dificuldade de cada questão do treino com o próprio modelo e treina só
nas que ele acerta às vezes, numa temperatura escolhida para maximizar essas
questões. As respostas usam a amostragem e o limite de tokens do treino (seção
`grpo`) e as alternativas embaralhadas. Para rodar os passos à mão:

```bash
# 1. fração de questões com sinal (com_sinal) em cada temperatura, 256 questões × 16 respostas (~30 min na H100)
python 05_selecionar.py temperaturas --temperaturas 0.6 0.8 1.0 1.2
# 2. acerto de cada questão do treino na temperatura escolhida, 16 respostas cada (~40 min)
python 05_selecionar.py dificuldade --temperatura resultados/temperaturas/escolha.json
# 3. treino nessas questões e nessa temperatura
python 04_treinar.py --variante A --nome grpo_sel_A --sobrepor resultados/dificuldade/sobrepor.yaml
```

**Escolha da temperatura.** A referência é a menor temperatura medida. Ficam
as temperaturas em que a acurácia cai no máximo 5 pontos (`--queda-max 0.05`)
e as respostas truncadas sobem no máximo 2 pontos (`--truncadas-max 0.02`);
entre elas, a de maior `com_sinal`. A tabela e a escolha ficam em
`resultados/temperaturas/temperaturas.md` e `escolha.json`.

**Seleção.** `resultados/dificuldade/` tem `por_questao.csv` (acertos de cada
questão), `selecao.json` (as questões com 0 < p < 1; `--maximo 0.75` tira
também as quase sempre certas) e `sobrepor.yaml`, que o `04_treinar.py
--sobrepor` aplica por cima da configuração:

```yaml
treino:
  selecao: resultados/dificuldade/selecao.json
grpo:
  temperature: 1.0   # a escolhida; a avaliação continua em avaliacao.temperature (0,6)
```

Para refazer a seleção (outro modelo, outra versão do dataset), apague
`resultados/temperaturas/` e `resultados/dificuldade/`. Com `SELECAO=0`, o
`run.sh` treina em todas as questões na temperatura do YAML, com os nomes
`grpo_X` do primeiro experimento.

Se o treino parar no meio, retome do último checkpoint (com o mesmo `--sobrepor`,
se houver; o `run.sh` faz isso sozinho):

```bash
python 04_treinar.py --variante A --retomar treinos/grpo_A/checkpoint-150
```

Outras opções: `--nome` para outro nome de pasta, `--semente` para repetir uma
variante com outra semente (ex.: `--variante A --semente 2 --nome grpo_A_s2`).

## 8. Escolher o checkpoint pela validação

A parada antecipada é feita depois do treino: cada checkpoint é avaliado na
validação (ENEM 2020-2021, 4 respostas por questão) e fica o melhor.

```bash
python 03_avaliar.py checkpoints treinos/grpo_A
```

Saída em `resultados/checkpoints_grpo_A/`: `por_checkpoint.csv`,
`acuracia_por_checkpoint.png` e `melhor.json` (caminho do melhor checkpoint).

Use **só a validação** para escolher. O teste e o teste limpo entram apenas
na etapa seguinte, com o checkpoint já escolhido.

## 9. Avaliar o modelo treinado

Com o caminho de `melhor.json`:

```bash
python 03_avaliar.py avaliar --nome grpo_A --adaptador treinos/grpo_A/checkpoint-NNN
```

Cada avaliação gera em `resultados/<nome>/`:

| Arquivo                                                                                                       | Conteúdo                                                                                                     |
| ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `config.json`                                                                                                 | modelo, adaptador, amostragem, calibração usada, versões, tempo                                              |
| `amostras.jsonl`                                                                                              | **dado cru**: uma linha por questão × resposta, com o texto gerado, a letra lida, se acertou, tokens, idioma |
| `tabelas/por_questao.csv`                                                                                     | acertos de cada questão (base das comparações)                                                               |
| `tabelas/resumo.csv`                                                                                          | por partição: acurácia (IC 95%), maj@8, pass@8, tokens, truncadas, formato, raciocínio em português          |
| `tabelas/por_prova.csv`, `por_area.csv`, `por_disciplina.csv`, `por_figura.csv`, `por_lingua_estrangeira.csv` | o mesmo resumo por grupo                                                                                     |
| `tabelas/curvas_k.csv`                                                                                        | pass@k e maj@k para k = 1 a 8                                                                                |
| `tabelas.md`                                                                                                  | todas as tabelas em Markdown                                                                                 |
| `graficos/`                                                                                                   | acurácia por partição e por área, curvas pass@k/maj@k, tamanho das respostas, idioma do raciocínio           |

A **acurácia** é a média, nas questões, da fração das 8 respostas corretas:
estima a acurácia de uma resposta única. **maj@8** é o voto da maioria e
**pass@8**, a fração de questões com pelo menos uma resposta certa.

Para refazer tabelas e gráficos sem gerar de novo (por exemplo, depois de
mudar o código do relatório):

```bash
python 03_avaliar.py relatorio resultados/grpo_A
```

## 10. Comparar modelos

```bash
python 03_avaliar.py comparar resultados/base resultados/grpo_A
```

Calcula a diferença B − A em cada partição, questão a questão: bootstrap
pareado na acurácia (IC 95% e p-valor) e teste exato de McNemar no voto da
maioria. Saída em `resultados/comparacao_base_vs_grpo_A/` (`comparacao.csv`,
`comparacao.md` e `comparacao.png`). Compare cada variante com a base e as
variantes entre si (ex.: `comparar resultados/grpo_A resultados/grpo_D`).

Para as figuras de análise dos dois experimentos juntos (dificuldade, temperatura,
dinâmica do treino, checkpoints, diferenças com IC, mapas de calor etc.), rode na
raiz do repositório:

```bash
python scripts/gerar_figuras.py --exp1 scripts --exp2 rl_enem_20261130/rl_enem_20261130 --saida figuras
```

`--exp1` e `--exp2` são as pastas com `resultados/` e `treinos/` de cada
experimento. As figuras e um README com a descrição de cada uma saem em `figuras/`.

Com `--relatorio --saida arxiv/figuras` sai a versão usada no relatório em LaTeX
(`arxiv/main.tex`): sem título dentro da figura, já que a legenda faz esse papel,
letras maiores e fonte Times.

## 11. Onde fica cada coisa

```
run.sh                        todas as etapas em sequência
instalar_ambiente.sh          cria o .venv
requirements.txt              dependências além de PyTorch, vLLM, TRL e PEFT
01_baixar_modelo.py ... 05_selecionar.py
enem_rl/                      prompt, leitura da resposta, recompensas, métricas, relatórios
.env.example, .env            token e caminhos (o .env fica fora do git)
configs/rl.yaml               hiperparâmetros
configs/rl.calibrado.yaml     calibração do servidor (fora do git)
.venv/                        ambiente Python
logs/<data>/                  registros do run.sh, um por etapa
modelos/Qwen__Qwen3-14B/      pesos do modelo
treinos/grpo_A/               checkpoint-25, checkpoint-50, ..., final/,
                              treino.json, historico.jsonl, curvas_treino.png
resultados/teste_rapido/      relatorio.md, relatorio.json, amostras, registros das tentativas
resultados/base/              avaliação da linha de base
resultados/grpo_A/            avaliação do modelo treinado
resultados/checkpoints_grpo_A/
resultados/comparacao_base_vs_grpo_A/
resultados/temperaturas/       temperatura das respostas no treino (05_selecionar.py)
resultados/dificuldade/        acerto por questão do treino, selecao.json, sobrepor.yaml
```

`modelos/`, `treinos/`, `resultados/` e `logs/` ficam fora do git. Para
trazer os resultados de volta, copie `resultados/` (as tabelas e os gráficos
são pequenos; `amostras.jsonl` tem o texto de todas as respostas), por exemplo
`scp -r usuario@servidor:~/rl_enem/resultados .`. Cada avaliação e treino
registra a versão do código (`hash_codigo`, e o commit do git se a pasta for
um clone), para saber depois com que código cada resultado foi gerado.

## 12. Problemas comuns

| Sintoma                                                                 | Causa provável e solução                                                                                           |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `PyTorch compilado para CUDA 13, mas o driver ... só suporta CUDA 12`   | Ambiente instalado sem o script; apague `.venv` e rode `instalar_ambiente.sh`                                      |
| `CUDA error: no kernel image` ou `libcudart.so.13` não encontrado       | Mesmo caso acima                                                                                                   |
| `Could not load this library: .../torchcodec/libtorchcodec_image.so`    | torchcodec do PyPI (CUDA 13) num driver de CUDA 12: rode de novo `bash instalar_ambiente.sh`, que fixa a versão `+cu129` |
| `401` / `Repository Not Found` ao baixar o dataset                      | `HF_TOKEN` ausente no `.env` ou sem acesso ao dataset privado                                                      |
| `CUDA out of memory` ou `No available memory for the cache blocks`      | Outro processo usando a GPU (`nvidia-smi`), ou a calibração ficou desatualizada: rode `02_teste_rapido.py` de novo |
| `... já tem checkpoints; use --retomar ou outro --nome`                 | Já existe um treino com esse nome: retome com `--retomar` ou use outro `--nome`                                    |
| `... já tem amostras; use --sobrescrever ou outro --nome`               | Já existe uma avaliação com esse nome                                                                              |
| Acurácia muito baixa e `formato_ok` perto de zero                       | O modelo não está escrevendo `Resposta: X`; confira as respostas em `amostras.jsonl`                               |
| Muitas respostas truncadas no treino (`completions/clipped_ratio` alto) | Limite de tokens curto: rode a calibração com `--max-treino` maior, se houver memória e tempo                      |

## 13. Roteiro sugerido

Com o `run.sh`: `ENSAIO=1 bash run.sh`, ler o relatório da calibração e
depois `bash run.sh`. Passo a passo:

1. [ ] Instalar, configurar o `.env` e baixar o modelo (seções 2 a 4)
2. [ ] Rodar o teste rápido e ler o relatório (seção 5)
3. [ ] Avaliar a linha de base (seção 6)
4. [ ] Escolher a temperatura e as questões de treino que dão sinal (seção 7, `05_selecionar.py`)
5. [ ] Ensaio curto de treino e depois o treino da variante A (seção 7)
6. [ ] Escolher o checkpoint e avaliar a variante A (seções 8 e 9)
7. [ ] Comparar com a base (seção 10)
8. [ ] Repetir 5 a 7 para B, C e D, conforme o tempo estimado na calibração
