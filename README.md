# RL ENEM

Aprendizado por reforço com recompensa verificável (GRPO) em questões de
Linguagens e Humanas de provas brasileiras. A proposta está em
[`arxiv/main.tex`](arxiv/main.tex).

Este repositório contém, por enquanto, a **construção do dataset**. A
verificação das fontes que estavam marcadas como incertas na proposta está em
[`docs/fontes.md`](docs/fontes.md).

## Instalação

```bash
pip install -e ".[dev]"
```

Requer Python 3.10+. Tudo roda em CPU.

## Construção do dataset

```bash
python -m rl_enem.build --config configs/dataset.yaml
```

Na primeira execução, os arquivos-fonte são baixados para `data/raw/` (cerca de
100 MB, a maior parte do BLUEX), e o SHA-256 de cada um fica em
`data/raw/MANIFEST.json`. Depois disso, `--offline` reconstrói sem acessar a
rede. `data/` não é versionado.

Saídas:

| Arquivo | Conteúdo |
|---|---|
| `data/processed/{train,val,test,test_clean}.jsonl` | Questões aceitas, uma por linha (esquema em `src/rl_enem/schema.py`) |
| `data/processed/stats.md` / `stats.json` | Contagens por partição, prova, área, e IC de 95% |
| `data/interim/excluded.jsonl` | Questões descartadas e o motivo |
| `data/interim/unlabeled.jsonl` | Questões ainda sem rótulo de área |
| `data/interim/figures/` | Recortes das figuras da Unicamp/Fuvest, para descrever |

### Partições

| Partição | Fonte | Edições | Questões |
|---|---|---|---:|
| train | ENEM Challenge; PDFs do INEP; BLUEX | ENEM 2009-2019; Unicamp e Fuvest 2018-2025 | 1.593 |
| val | PDFs do INEP (caderno ledor) | ENEM 2020-2021 | 189 |
| test | `maritaca-ai/enem` | ENEM 2022-2024 | 270 |
| test_clean | PDFs da Comvest e da Fuvest | Unicamp e Fuvest 2027 | 82 (38 Unicamp + 44 Fuvest) |

Questões do treino quase idênticas a alguma questão de avaliação são removidas
(`decontamination_threshold`). Hoje nenhuma é removida.

### Formato de cada questão

```json
{"id": "enem2019_q023", "source": "inep", "exam": "ENEM", "year": 2019, "number": 23,
 "statement": "...", "alternatives": ["...", "...", "...", "...", "..."], "answer": "C",
 "area": "linguagens", "foreign_language": null, "has_figure": true,
 "figure_description_source": "ledor", "split": "train",
 "topic": null, "topic_secondary": null, "cognitive_demand": null, "meta": {}}
```

Figuras entram como texto (`Descrição da imagem: ...`) no enunciado. Os campos
`topic` e `cognitive_demand` serão preenchidos na etapa de rotulagem.

## Treino e avaliação (máquina com GPU)

A pasta [`scripts/`](scripts/) é autossuficiente: é ela que vai para a
máquina com a GPU, sem o resto do repositório (código em `scripts/enem_rl/`,
hiperparâmetros em `scripts/configs/rl.yaml`, dependências em
`scripts/requirements.txt`). O passo a passo completo, com o que conferir em
cada etapa e os problemas comuns, está em
[`scripts/README.md`](scripts/README.md). Para rodar tudo de uma vez, parando
no primeiro erro e retomando de onde parou:

```bash
scp -r scripts usuario@servidor:~/rl_enem   # depois, no servidor:
cd ~/rl_enem
cp .env.example .env                        # preencha HF_TOKEN
ENSAIO=1 bash run.sh                        # fluxo completo com poucas questões
bash run.sh                                 # experimento completo
```

Etapa por etapa, dentro da pasta `scripts/` no servidor (Linux, Python 3.12):

```bash
bash instalar_ambiente.sh      # .venv com PyTorch, vLLM, TRL e PEFT
source .venv/bin/activate
python 01_baixar_modelo.py     # Qwen3-14B (~30 GB) e o dataset
python 02_teste_rapido.py      # ambiente e calibração (~1 h)
python 03_avaliar.py avaliar --nome base
python 04_treinar.py --variante A
python 03_avaliar.py checkpoints treinos/grpo_A
python 03_avaliar.py avaliar --nome grpo_A --adaptador treinos/grpo_A/checkpoint-NNN
python 03_avaliar.py comparar resultados/base resultados/grpo_A
```

| Script | O que faz |
|---|---|
| `instalar_ambiente.sh` | Escolhe a versão do vLLM/PyTorch pelo driver: o vLLM do PyPI é compilado para CUDA 13 (driver >= 580); com driver de CUDA 12 (ex.: 12.4) usa o vLLM 0.32.0 `+cu129` |
| `01_baixar_modelo.py` | Baixa o modelo para `MODELOS_DIR` e o dataset privado para o cache |
| `02_teste_rapido.py` | Confere versões, GPU e driver e valida o `GRPOConfig`; mede o tamanho das respostas e calibra o limite de tokens e o uso de memória (ver abaixo); estima a duração de cada treino |
| `03_avaliar.py` | `avaliar`: K amostras por questão, dados crus (`amostras.jsonl`), tabelas (CSV e Markdown) e gráficos. `checkpoints`: acurácia na validação de cada checkpoint (parada antecipada). `comparar`: bootstrap pareado e McNemar entre duas avaliações. `relatorio`: refaz tabelas e gráficos |
| `04_treinar.py` | GRPO com LoRA (TRL, vLLM colocado na mesma GPU) numa das variantes de recompensa A-D |

Caminhos e o token ficam em `scripts/.env` (modelo em
`scripts/.env.example`); os hiperparâmetros, em `scripts/configs/rl.yaml`. O
prompt, a leitura da resposta ("Resposta: X" depois do raciocínio) e as
recompensas estão em `scripts/enem_rl/` e são os mesmos na avaliação e no
treino. Os testes locais (`python -m pytest`) importam esse pacote de
`scripts/`.

### Calibração no servidor

O `02_teste_rapido.py` ajusta, na própria máquina, os valores que dependem do
modelo e da GPU:

* **Tamanho das respostas:** gera 4 respostas para 32 questões do treino e 16
  da validação com teto de 16.384 tokens e escolhe o menor limite (em degraus
  de 1.024 a 16.384) que corta no máximo 5% das respostas no treino
  (`grpo.max_completion_length`, até 8.192) e 1% na avaliação
  (`avaliacao.max_tokens`). O contexto do vLLM segue do prompt mais longo.
* **Memória:** roda 2 passos de treino de verdade, em processos separados, com
  as respostas forçadas ao limite (pior caso), testando a fração da GPU do vLLM
  e o micro-lote do mais rápido ao mais conservador (sempre 64 respostas por
  passo). Fica com o primeiro que não estoura; se nenhum couber, reduz o limite
  de tokens um degrau e tenta de novo.

O resultado vai para `scripts/configs/rl.calibrado.yaml` (fora do git), que o
`03_avaliar.py` e o `04_treinar.py` aplicam por cima de `configs/rl.yaml` e
registram em cada execução. O relatório fica em
`scripts/resultados/teste_rapido/relatorio.md`. Para refazer, rode o teste de novo;
para voltar aos valores do `rl.yaml`, apague o arquivo calibrado.

### Teste local em Docker

Antes de mandar a pasta para o servidor, dá para rodar o fluxo inteiro
(`ENSAIO=1 bash run.sh`) num contêiner CUDA 12.4 com só o conteúdo de
`scripts/` e um modelo pequeno (Qwen3-0.6B), numa GPU local de 8 GB ou mais:

```bash
bash docker/teste_local.sh
```

O contêiner instala os mesmos pacotes `+cu129` do cluster (`DRIVER_NVIDIA=550`)
e não tem o CUDA Toolkit (sem `nvcc`), como pior caso. As saídas ficam em
`docker/saida/` (fora do git). No Windows, o WSL precisa de memória suficiente
(16 GB no `.wslconfig`).

## Publicação no Hugging Face

```bash
python -m rl_enem.publish
```

Envia as partições de `data/processed/` (em Parquet) e um cartão do dataset
para o repositório **privado** `RodrigoLimaRFL/rl-enem`. O teste limpo só serve
para medir contaminação enquanto não circular publicamente, e parte das fontes
não declara licença; por isso o script recusa publicar num repositório público
sem `--public`. `--dry-run` só gera os arquivos em `data/hf/`. Requer
`hf auth login`.

## Revisão das descrições de figuras

```bash
python -m rl_enem.review
```

Abre, em `http://127.0.0.1:8765`, uma interface para conferir as descrições de
`annotations/figuras/*.yaml` lado a lado com os recortes das figuras (e com a
página do PDF, com a figura destacada). Dá para editar a descrição, o ponto de
inserção no enunciado e os trechos a remover, ver o enunciado como ele entra no
dataset e marcar a questão como revisada. Ao salvar, a anotação é validada
contra o enunciado extraído e só a entrada editada é reescrita no YAML.

Atalhos: `Ctrl+S` salva; `Ctrl+Enter` salva como revisada e vai para a próxima;
`Alt+↑/↓` navega. Precisa do build rodado antes (lê
`data/interim/figures/<prova>/questoes.json`).

## Passos manuais pendentes

1. **Revisar as descrições das figuras da Unicamp e da Fuvest 2027**
   (escritas por LLM) com `python -m rl_enem.review`, ou editando
   `annotations/figuras/{unicamp,fuvest}_2027.yaml` à mão e marcando
   `revisado: sim`. O formato do arquivo está em `src/rl_enem/figures.py`. Sem
   descrição, uma questão com figura fica de fora.
2. **Revisar as áreas da Fuvest 2027** em `annotations/areas/fuvest_2027.csv`
   (rascunho por LLM; marcar `revisado` como `sim`).

O site da Fuvest não permite download automatizado. Para refazer o build do
zero, salve o caderno V1 em `data/raw/fuvest/2027/prova.pdf` e o gabarito em
`data/raw/fuvest/2027/gabarito.pdf` (ou digite-o em
`annotations/gabaritos/fuvest_2027.csv`, colunas `numero,gabarito`).

## Testes

```bash
python -m pytest
```

Os testes de integração (`tests/test_integration.py`) usam os PDFs de
`data/raw/` e são pulados se o build ainda não rodou.

## Estrutura

```
configs/dataset.yaml        partições, filtros e fontes
annotations/                rótulos manuais (áreas, descrições de figura, gabaritos)
docs/fontes.md              verificação das fontes de dados
src/rl_enem/
  build.py                  orquestra download, filtros, descontaminação e saídas
  schema.py                 esquema Question e validação
  enem.py                   área de cada questão do ENEM pelo número
  pdf_text.py               extração de texto de PDF (colunas, fontes quebradas)
  figures.py                lê, aplica e grava as descrições de figura anotadas
  review.py, review_ui.html interface web local de revisão das descrições
  publish.py                publica as partições no Hugging Face
  sources/huggingface.py    ENEM Challenge, maritaca-ai/enem, BLUEX
  sources/inep.py           ENEM 2018-2021 dos PDFs oficiais (caderno ledor)
  sources/vestibular.py     Unicamp e Fuvest dos PDFs oficiais
scripts/                    pasta autossuficiente para a GPU (vai sozinha para o servidor)
  run.sh                    roda todas as etapas em sequência, parando no primeiro erro
  instalar_ambiente.sh      cria o .venv (requirements.txt + PyTorch/vLLM/TRL/PEFT)
  01_ ... 04_*.py           download, teste rápido e calibração, avaliação, treino
  enem_rl/                  prompt, leitura da resposta, recompensas, métricas, relatórios
  configs/rl.yaml           hiperparâmetros
tests/
```
