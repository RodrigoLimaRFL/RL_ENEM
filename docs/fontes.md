# Verificação das fontes de dados

Este documento registra o que foi conferido sobre os trechos em vermelho da
Seção "Dados" da proposta (`arxiv/main.tex`) antes de escrever o código, e as
decisões que resultaram disso. Verificação feita em 29/10/2026.

## Resumo

| Item em vermelho | Resultado |
|---|---|
| Treino com "1.000 a 1.300" questões | **1.593** (ENEM 2009-2019: 888; BLUEX 2018-2025: 705) |
| Validação "a contar" | **189** (ENEM 2020: 95; ENEM 2021: 94) |
| Teste principal "cerca de 270" | **270** (90 por edição, 2022-2024) |
| Teste limpo "70 a 90" | Unicamp 2027: **39** questões de L+H (rótulo provisório); Fuvest 2027 ainda não aplicada. Ver abaixo |
| "Fuvest tem 80 questões" | **Incorreto para 2018-2025**: o BLUEX traz 90 questões por ano da USP/Fuvest. O número de 2027 ainda precisa ser conferido na prova |
| IC "±10 pp" com 70-90 questões | ±11,7 pp (n=70) a ±10,3 pp (n=90), IC normal de 95% com p=0,5. O `stats.md` calcula o valor real |
| Fonte do ENEM 2018-2019 | Nenhum conjunto pronto é confiável; **extraído dos PDFs oficiais do INEP** |
| Fonte do ENEM 2020-2021 (validação) | Idem: **PDFs oficiais do INEP** |
| BLUEX até 2025 | **Confirmado**: Unicamp e USP de 2018 a 2025 no repositório do Hugging Face, com legendas de imagem |
| ENEM 2024 no `maritaca-ai/enem` | **Confirmado**, licença Apache-2.0 |
| Data da Fuvest 2027 | 1/11/2026 no calendário mais recente (maio/2026); notícias de março falavam em 15/11. Unicamp 2027: aplicada em 18/10/2026, gabarito em 21/10 (**confirmado**: os PDFs estão no site da Comvest) |

Os demais itens em vermelho (licença do Qwen3-14B, referência da LoRA, H100,
memória, detector de idioma, pesos das recompensas) não fazem parte da
construção do dataset e não foram verificados nesta etapa.

## Conjuntos avaliados para o ENEM 2018-2021

| Conjunto | Cobertura | Problema |
|---|---|---|
| Zenodo 8301716 (Santos e Campelo, UFCG, 2023, MIT, DOI 10.5281/zenodo.8301716) | 2011-2020 e 2022 | É o conjunto "Zenodo/UFCG" citado na proposta; os autores são Matheus Lisboa Oliveira dos Santos e Cláudio Elízio Calazans Campelo. Não tem 2010 nem 2021, e a extração é parcial (cerca de 55-65 questões de L+H por ano; 2018 não tem Natureza nem Matemática) |
| `AndreMitri/ENEM_multimodal_2021_to_2022` | 2021-2022 | Provavelmente é o "ENEM multilíngue" citado. **Todas as questões têm 4 alternativas**: uma das cinco originais foi removida, então não é a prova oficial |
| `CEIA-GAIA-EDU/gaia-edu-enem` | 2020-2024 | O texto de 2021 vem corrompido (`/g54/g44...`), e só ~80 questões por dia |
| `candido-ai/enem-ocr` | 1998-2024 | Alternativas reescritas por LLM em parte das questões (ex.: `enem_2019_q26`); o próprio cartão diz "work-in-progress" |

Por isso o ENEM 2018-2021 é extraído do **caderno 9 (laranja, ledor) do 1º
dia** de cada edição, publicado pelo INEP. Esse caderno reúne Linguagens e
Humanas e substitui as figuras por descrições textuais escritas pelo INEP, que
é o tratamento que a proposta pede para questões com figura. Resultado: 95
questões por ano (90 mais as 5 da outra língua estrangeira), todas casadas com
o gabarito oficial.

Os PDFs de 2021 usam fontes cujo mapeamento de caracteres está quebrado (o
texto extraído sai embaralhado, como `S ìî§•#£îÜ` no lugar de `A história`). O
módulo `rl_enem.pdf_text` recupera o texto pelo nome do glifo no subconjunto CFF
embutido (`gNN`, índice na ordem de glifos da Arial). A Arial segue a ordem
padrão do Macintosh até o glifo 171 e fica deslocada em uma posição a partir
do 172; isso foi conferido em contexto (QUESTÕES, CARTÃO, Árabe, "fi", aspas).

## Outras verificações

* **ENEM Challenge** (`eduagarcia/enem_challenge`): cobre 2009-2017 (inclui a 2ª
  aplicação de 2016) e **também 2022 e 2023**, que são descartados por estarem
  no teste. Não tem questões com imagem nem de língua estrangeira.
* **Ordem das áreas no ENEM**, conferida pela frequência de termos de cada área
  nos intervalos de questões: em 2009, 1-45 é Natureza e 46-90 é Humanas; de
  2010 a 2016, 1-45 é Humanas e 46-90 é Natureza (Linguagens 91-135); a partir
  de 2017, 1-45 é Linguagens e 46-90 é Humanas. A língua estrangeira começou em
  2010. Com isso, o filtro de área do ENEM é feito pelo número da questão, sem
  precisar de classificação automática.
* **BLUEX**: as disciplinas já vêm rotuladas (`subject`). Questões que misturam
  Linguagens/Humanas com Natureza/Matemática são excluídas. As legendas usadas
  por padrão são as `blind_captions` (geradas sem ver a questão), para não
  antecipar a interpretação pedida; isso pode ser trocado em `configs/dataset.yaml`.
* **maritaca-ai/enem**: 180 questões por edição; nas questões 1-5 traz só a
  opção de inglês. As figuras vêm com a descrição do caderno ledor.
* **Unicamp 2027**: 72 questões, 4 alternativas, quatro versões com ordem
  diferente (Q/Y, R/Z, S/W, T/X). Usamos a versão Q/Y. A prova é organizada em
  blocos por disciplina; L+H são as questões 1-7 (História), 27-38 (Português),
  39-41 (Sociologia), 49-55 (Geografia), 56-62 (Inglês) e 70-72 (Filosofia).
  Esses rótulos estão em `annotations/areas/unicamp_2027.csv` (rascunho por
  LLM, conferido pelo autor). A questão 58 tem alternativas em imagem e fica de
  fora. Das 38 restantes, 14 têm figura (fotos, gráficos, mapas, um diagrama e
  uma tabela); as descrições textuais estão em
  `annotations/figuras/unicamp_2027.yaml`, aguardando revisão.
* **Fuvest**: o site bloqueia downloads automatizados; os PDFs precisam ser
  baixados manualmente. A Fuvest também aplica quatro versões (V1-V4).

## Contagem esperada do teste limpo

Unicamp 2027: 38 questões de L+H extraíveis (39 menos a 58). Se a Fuvest 2027
mantiver o perfil de 2018-2025 no BLUEX (41 a 48 questões de L+H por ano depois
dos filtros), o teste limpo terá cerca de 80-85 questões, o que fica dentro da
faixa de 70 a 90 da proposta. O IC de 95% para n=84 é de ±10,7 pp.
