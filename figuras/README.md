# Figuras

Geradas por `scripts/gerar_figuras.py` a partir dos resultados dos dois experimentos.
`diferencas.csv` traz as diferenças para o modelo-base (p.p.) usadas na figura 7; a linha `exp=0` é a variação do próprio modelo-base entre as duas rodadas.

## 01_particoes.png

Número de questões em cada partição, separado em Humanas e Linguagens.

![01_particoes.png](01_particoes.png)

## 02_dificuldade_treino.png

Distribuição de acertos em 16 respostas por questão de treino, que definiu as 359 questões do experimento 2.

![02_dificuldade_treino.png](02_dificuldade_treino.png)

## 03_temperatura.png

Efeito da temperatura de amostragem nas questões de treino; o círculo marca a escolhida.

![03_temperatura.png](03_temperatura.png)

## 04_acertos_por_grupo.png

Distribuição do número de acertos por grupo de 8 respostas durante o treino; só os grupos entre 1 e 7 têm vantagem diferente de zero.

![04_acertos_por_grupo.png](04_acertos_por_grupo.png)

## 05_dinamica_treino.png

Curvas de treino por passo: fração de grupos sem gradiente, acerto médio, comprimento e truncamento das respostas (linha fina: valor do passo; grossa: média móvel).

![05_dinamica_treino.png](05_dinamica_treino.png)

## 06_checkpoints_validacao.png

Acurácia na validação de cada checkpoint salvo, sobre a faixa do IC 95% do modelo-base; a estrela é o checkpoint escolhido para a avaliação final.

![06_checkpoints_validacao.png](06_checkpoints_validacao.png)

## 07_diferencas_forest.png

Gráfico de floresta das diferenças para o modelo-base, por partição e com as 541 questões agrupadas; a faixa cinza é a variação do próprio modelo-base entre as duas rodadas.

![07_diferencas_forest.png](07_diferencas_forest.png)

## 08_heatmap_area.png

Mapas de calor da acurácia por partição e área de cada modelo, e da diferença para o modelo-base do mesmo experimento.

![08_heatmap_area.png](08_heatmap_area.png)

## 09_pass_maj_k.png

Fração de questões com pelo menos uma resposta certa e acurácia da alternativa mais votada, em função do número de respostas, no modelo-base; a distância entre a primeira curva com 8 respostas e a acurácia média limita o ganho possível do RLVR.

![09_pass_maj_k.png](09_pass_maj_k.png)

## 10_matriz_questoes.png

Matriz de acertos por questão do modelo-base contra cada variante do experimento 2; fora da diagonal estão as questões em que um dos dois acertou mais.

![10_matriz_questoes.png](10_matriz_questoes.png)

## 11_tokens_violino.png

Distribuição do comprimento das respostas do modelo-base: as erradas tendem a ser mais longas.

![11_tokens_violino.png](11_tokens_violino.png)

## 12_acuracia_por_prova.png

Acurácia do modelo-base por prova e ano, nas duas rodadas de avaliação (limites de 3.072 e 2.048 tokens).

![12_acuracia_por_prova.png](12_acuracia_por_prova.png)

## 13_discordancias_mcnemar.png

Questões em que só o modelo-base ou só a variante acerta pelo voto da maioria (os pares discordantes do teste de McNemar), somadas nas três partições.

![13_discordancias_mcnemar.png](13_discordancias_mcnemar.png)

## 14_acuracia_final.png

Acurácia final do modelo-base e das quatro variantes em cada partição, nos dois experimentos.

![14_acuracia_final.png](14_acuracia_final.png)
