#!/usr/bin/env bash
# Roda o experimento inteiro, na ordem, e para no primeiro erro.
#
# Só depende desta pasta (scripts/): pode ser copiada sozinha para a máquina
# de treino. O .env, o .venv e as saídas (modelos/, resultados/, treinos/,
# logs/) ficam aqui dentro, de onde quer que o run.sh seja chamado.
#
#   cp .env.example .env             # e preencha HF_TOKEN
#   bash run.sh                      # tudo: instalação, download, calibração, linha de base, seleção e variantes A-D
#   SELECAO=0 bash run.sh            # treina em todas as questões, na temperatura do YAML (como no 1º experimento)
#   ENSAIO=1 bash run.sh             # o mesmo fluxo com poucas questões e passos (~1-2 h), para conferir
#   VARIANTES="A D" bash run.sh      # só algumas variantes
#   PULAR="instalar baixar" bash run.sh   # pula etapas (nomes abaixo)
#
# Etapas: instalar, baixar, calibrar, base, temperaturas, dificuldade e, para
# cada variante X: treino_X, checkpoints_X, avaliar_X, comparar_X.
#
# Seleção (SELECAO=1, o padrão): "temperaturas" mede a fração de questões com
# acertos e erros em cada temperatura e escolhe uma; "dificuldade" mede o acerto
# de cada questão do treino nessa temperatura e grava as que dão sinal ao GRPO.
# Os treinos usam só essas questões e essa temperatura e se chamam grpo_sel_X.
#
# Pode ser rodado de novo depois de uma falha: etapas já concluídas são
# puladas e um treino interrompido continua do último checkpoint. Para refazer
# uma etapa, apague a saída dela (por exemplo resultados/base/ ou
# configs/rl.calibrado.yaml). Os registros ficam em logs/<data>/.
#
# Rode dentro do tmux: o experimento completo leva dias.

set -Eeuo pipefail
cd "$(dirname "$0")"

VARIANTES=${VARIANTES:-"A B C D"}
PULAR=${PULAR:-}
ENSAIO=${ENSAIO:-0}
SELECAO=${SELECAO:-1}
PY=${PY:-python}   # interpretador (o padrão é o python do .venv ativado)

# Caminhos do .env (os scripts Python também o leem; aqui só para achar as saídas).
# Como nos scripts Python, uma variável já definida no ambiente tem precedência.
if [[ -f .env ]]; then
  while IFS= read -r linha || [[ -n "$linha" ]]; do
    linha=${linha%$'\r'}
    [[ "$linha" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    chave=${BASH_REMATCH[1]}
    valor=${BASH_REMATCH[2]}
    valor=${valor%\"}; valor=${valor#\"}; valor=${valor%\'}; valor=${valor#\'}
    if [[ -z "${!chave+x}" ]]; then export "$chave=$valor"; fi
  done < .env
fi
RESULTADOS=${RESULTADOS_DIR:-resultados}
TREINOS=${TREINOS_DIR:-treinos}
CONFIG_YAML=${CONFIG:-configs/rl.yaml}
CALIBRADO="${CONFIG_YAML%.yaml}.calibrado.yaml"

LOGS="logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGS"
ETAPA="início"
LOG_ATUAL=""

falhou() {
  local code=$?
  echo
  echo "!! Falhou na etapa '$ETAPA' (código $code)."
  if [[ -n "$LOG_ATUAL" ]]; then echo "!! Registro: $LOG_ATUAL"; fi
  echo "!! Corrija e rode de novo: as etapas concluídas serão puladas."
  exit "$code"
}
trap falhou ERR
trap 'echo; echo "!! Interrompido na etapa $ETAPA."; exit 130' INT TERM

pular() { [[ " $PULAR " == *" $1 "* ]]; }

# etapa <nome> <comando...>: roda com registro em logs/; o pipefail faz a falha do
# comando (e não a do tee) interromper o script
etapa() {
  ETAPA=$1
  shift
  LOG_ATUAL="$LOGS/$ETAPA.log"
  echo
  echo "== $(date '+%d/%m %H:%M') $ETAPA: $*"
  "$@" 2>&1 | tee "$LOG_ATUAL"
}

feito() { echo; echo "== $1: já concluída, pulando ($2)"; }

if [[ "$ENSAIO" == 1 ]]; then
  PREFIXO="ensaio_"
  AVAL=(--limite 10 --amostras 2)
  TREINO=(--max-passos 3 --limite 24)
  TEMPERATURAS=(--questoes 16 --amostras 4)
  DIFICULDADE=(--limite 48 --amostras 4)
  echo "Modo ENSAIO: poucas questões e passos; saídas com o prefixo $PREFIXO"
else
  PREFIXO=""
  AVAL=()
  TREINO=()
  TEMPERATURAS=()
  DIFICULDADE=()
fi

# 0. Ambiente -------------------------------------------------------------------
if ! pular instalar; then
  if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    # a marca é gravada no fim de uma instalação bem-sucedida (e falta em .venv antigos)
    if [[ ! -f .venv/.instalado ]]; then
      etapa instalar bash instalar_ambiente.sh
    fi
    # shellcheck disable=SC1091
    source .venv/bin/activate
  fi
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN vazio: preencha o .env (cp .env.example .env)." >&2
  exit 1
fi

# 1. Modelo e dataset ------------------------------------------------------------
if ! pular baixar; then
  etapa baixar $PY 01_baixar_modelo.py
fi

# 2. Calibração do tamanho das respostas e da memória --------------------------------
if ! pular calibrar; then
  # sem a parte de memória, a calibração não terminou (o 02 grava só o tamanho e sai com erro)
  if [[ -f "$CALIBRADO" ]] && grep -q per_device_train_batch_size "$CALIBRADO"; then
    feito calibrar "$CALIBRADO existe"
  else
    etapa calibrar $PY 02_teste_rapido.py
  fi
fi

# avaliar_se_preciso <etapa> <nome> [args...]
avaliar_se_preciso() {
  local nome_etapa=$1 nome=$2
  shift 2
  if [[ -f "$RESULTADOS/$nome/tabelas/resumo.csv" ]]; then
    feito "$nome_etapa" "$RESULTADOS/$nome"
  else
    # amostras de uma rodada interrompida são refeitas
    etapa "$nome_etapa" $PY 03_avaliar.py avaliar --nome "$nome" --sobrescrever "$@" "${AVAL[@]}"
  fi
}

# 3. Linha de base -----------------------------------------------------------------
BASE="${PREFIXO}base"
if ! pular base; then
  avaliar_se_preciso base "$BASE"
fi

# 4. Questões que dão sinal e temperatura do treino ------------------------------
SOBREPOR=()
TREINO_NOME="grpo_"
if [[ "$SELECAO" == 1 ]]; then
  TEMPS="$RESULTADOS/${PREFIXO}temperaturas"
  DIF="$RESULTADOS/${PREFIXO}dificuldade"
  if ! pular temperaturas; then
    if [[ -f "$TEMPS/escolha.json" ]]; then
      feito temperaturas "$TEMPS/escolha.json"
    else
      etapa temperaturas $PY 05_selecionar.py temperaturas --nome "${PREFIXO}temperaturas" "${TEMPERATURAS[@]}"
    fi
  fi
  if ! pular dificuldade; then
    if [[ -f "$DIF/sobrepor.yaml" ]]; then
      feito dificuldade "$DIF/sobrepor.yaml"
    else
      etapa dificuldade $PY 05_selecionar.py dificuldade --nome "${PREFIXO}dificuldade" \
        --temperatura "$TEMPS/escolha.json" "${DIFICULDADE[@]}"
    fi
  fi
  SOBREPOR=(--sobrepor "$DIF/sobrepor.yaml")
  TREINO_NOME="grpo_sel_"
fi

# 5. Variantes -------------------------------------------------------------------
for v in $VARIANTES; do
  nome="${PREFIXO}${TREINO_NOME}$v"
  dir="$TREINOS/$nome"

  if ! pular "treino_$v"; then
    if [[ -f "$dir/final/adapter_config.json" ]]; then
      feito "treino_$v" "$dir/final"
    else
      ultimo=$(ls -d "$dir"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
      retomar=()
      if [[ -n "$ultimo" ]]; then
        retomar=(--retomar "$ultimo")
        echo "Retomando $nome de $ultimo"
      fi
      etapa "treino_$v" $PY 04_treinar.py --variante "$v" --nome "$nome" "${TREINO[@]}" "${SOBREPOR[@]}" "${retomar[@]}"
    fi
  fi

  melhor_json="$RESULTADOS/checkpoints_$nome/melhor.json"
  if ! pular "checkpoints_$v"; then
    if [[ -f "$melhor_json" ]]; then
      feito "checkpoints_$v" "$melhor_json"
    else
      etapa "checkpoints_$v" $PY 03_avaliar.py checkpoints "$dir" "${AVAL[@]}"
    fi
  fi

  if ! pular "avaliar_$v"; then
    ETAPA="avaliar_$v"
    LOG_ATUAL=""
    melhor=$(python -c "import json, sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['caminho'])" \
             "$melhor_json")
    echo "Checkpoint escolhido pela validação: $melhor"
    avaliar_se_preciso "avaliar_$v" "$nome" --adaptador "$melhor"
  fi

  if ! pular "comparar_$v"; then
    etapa "comparar_$v" $PY 03_avaliar.py comparar "$RESULTADOS/$BASE" "$RESULTADOS/$nome"
  fi
done

ETAPA="fim"
echo
echo "== $(date '+%d/%m %H:%M') Concluído. Resultados em $RESULTADOS/, registros em $LOGS/."
for v in $VARIANTES; do
  c="$RESULTADOS/comparacao_${BASE}_vs_${PREFIXO}${TREINO_NOME}$v/comparacao.md"
  if [[ -f "$c" ]]; then echo "  $c"; fi
done
