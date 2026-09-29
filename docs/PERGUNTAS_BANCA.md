# Perguntas prováveis da banca e como responder

Cada resposta indica a evidência no repositório (código, teste ou tabela) e a referência. Onde a
resposta depende dos resultados, está marcado **[após a rodada]**. Regra geral: afirme só o que o
intervalo de confiança sustenta; onde não houver evidência, diga "não testamos".

## A. Problema e escopo

**Por que PM2,5 horário e por que 48 h → 24 h?**
O horizonte de 24 h corresponde à previsão do dia seguinte e à escala do padrão de qualidade do ar de 24 h
(Resolução CONAMA 491/2018, revogada pela 506/2024: confirmar os valores vigentes antes de citar). A janela
de 48 h cobre dois ciclos diários e contém as defasagens de 24 h e 48 h dos previsores ingênuos e do resíduo
sazonal. É uma decisão de projeto, não um ótimo. A sensibilidade (`window`: 24, 48, 72 e 96 h, julgada só
na validação) mostra se a conclusão depende dela **[após a rodada]**; o erro por horizonte (H1 a H24)
descreve a degradação com a antecedência.

**Por que uma estação (Sapo)?**
Foi a de dados menos ruins entre as estações da FEAM disponíveis; nas demais os resultados pioraram para
todos os modelos (campanhas anteriores). Aprendizado global sobre várias séries é uma linha estabelecida
(Montero-Manso e Hyndman, 2021), mas exige séries comparáveis. Declarado como limitação de generalização.

## B. Dados

**Quais variáveis os modelos usam? Não há meteorologia?**
Para o Sapo, todas as colunas meteorológicas e de gases estão 100% vazias; só existem PM2,5, PM10 (83,5% de
cobertura) e PTS (86%). PTS tem correlação 0,89 com PM10 e 0,41 com PM2,5 (PM10: 0,58), logo é quase
redundante e não foi incluída. Todos os modelos recebem o mesmo conjunto (`tests/test_input_parity.py`):
passado = PM2,5, PM10, indicadores de ausência, hora/dia/mês e Fourier das 48 h anteriores; futuro conhecido =
20 termos de Fourier e dois substitutos causais de PM10 (PM10(t-24) e sua tendência).

**Como a imputação evita vazamento?**
Interpolação linear só dentro do treino; depois do corte, só propaga o último valor. Na HPO, cada dobra
recria o conjunto a partir do bruto truncado (`src/data/thesis_dataset.py`,
`tests/test_thesis_dataset.py`).

**Por que ignorar alvos imputados na avaliação? Isso tem referência?**
É a convenção dos *benchmarks* de previsão com lacunas (Li et al., 2018, DCRNN, excluem valores ausentes de
MAE/RMSE/MAPE). Justificativa de validade: um alvo imputado é uma estimativa do imputador, e medir contra
ele premia previsões suaves. Não achamos artigo de PM2,5 que trate explicitamente disso: é decisão
metodológica com sensibilidade (`sensibilidade_imputados_*`: MAE com alvos imputados; a ordenação muda?)
**[após a rodada]**. Limitação: ausência informativa (Little e Rubin, 2019).

## C. Modelos

**Por que estes modelos e não Transformers?**
Comparar famílias recorrentes e baseadas em atributos sob contrato causal; Transformers exigiriam nova
família, espaço de busca e orçamento próprios, e a literatura não garante vantagem (Zeng et al., 2023).

**Por que a atenção "não faz nada"?**
No Seq2Seq canônico da campanha anterior foi observada quase uniforme (entropia normalizada 0,97 a 0,99; massa em lag-24 igual à uniforme, 1/48).
A implementação está correta (compara com a fórmula de Bahdanau em `tests/test_reference_implementations.py`).
Causas conhecidas: o estado do LSTM já resume o passado, a série é suave, e a atenção de Bahdanau não busca
períodos sazonais sozinha (Cinar et al., 2017). A leitura correta é a contraprova (Jain e Wallace, 2019): se
a atenção uniforme dá o mesmo erro, a atenção temporal não é decisiva **[após a rodada]**. O Seq2Seq novo usa
faixas de defasagem alinhadas ao dia anterior, que é uma resposta estrutural, e as ablações (sem reinício, com
*input feeding*, sem faixas, sem consulta do horizonte) mostram o que sustenta o ganho, se houver.

**Por que MoE, multi-cabeça, atenção guiada, etc. não entraram?**
Foram testados ou considerados em campanhas exploratórias sem ganho determinístico; sem hipótese que os
justifique, ampliam os graus de liberdade. Foram removidos do código (`REMOVED_OPTIONS`); o código antigo está
na tag `legacy-exploratory-campaigns`.

**Por que o XGBoost é por horizonte?**
Estratégia direta (Taieb et al., 2012): cada horizonte usa todas as janelas com alvo observado, a mesma regra
de máscara das redes. A versão multi-saída anterior usava só janelas com 24 saídas observadas (~30% delas) e
estourava os 8 GB da GPU. Sem retorno à CPU (inviável em tempo).

## D. Treino e busca

**O treino é idêntico entre modelos?**
Sim, exceto o que não se pode igualar (declarado): XGBoost não tem épocas; LSTM recursiva não tem resíduo.
`tests/test_thesis_protocol.py` falha se qualquer caso divergir. Hiperparâmetros dos fatores reaproveitam os do
Huber (viés possível): `hpo_check` mede esse viés em duas arquiteturas **[após a rodada]**.

**A busca é suficiente (24 tentativas)?**
Busca aleatória com poucas dezenas de tentativas costuma bastar quando poucos hiperparâmetros importam
(Bergstra e Bengio, 2012); o TPE é mais eficiente que a busca aleatória. O Hyperband só poda depois do
aquecimento (época 4) e só na primeira dobra, e o número de podas é registrado.

**Por que 3 ou 4 sementes?**
A dispersão entre sementes (~0,03 de MAE) é do tamanho das diferenças entre modelos; a comparação principal
usa 4 e a média por origem entre sementes; as ablações usam 3 porque são direcionais.

## E. Avaliação

**Por que estas métricas e testes?**
MAE/RMSE (Willmott e Matsuura, 2005; Chai e Draxler, 2014), WAPE e sMAPE (Hyndman e Koehler, 2006; Makridakis,
1993), habilidade contra ingênuos, bootstrap circular em blocos de 168 h (Politis e Romano, 1992; Künsch, 1989)
e Diebold-Mariano com Newey-West e correção HLN (Diebold e Mariano, 1995; Harvey et al., 1997). Todos
verificados contra implementações de referência (`tests/test_reference_implementations.py`), inclusive a
cobertura do IC sob dependência AR(1).

**Múltiplas comparações?**
As comparações confirmatórias são pré-especificadas (contra a LSTM direta e a média móvel de 24 h); a matriz
de todos os pares é descritiva. Não se aplica correção de multiplicidade às pré-especificadas; afirma-se
"melhor" só quando o IC exclui zero, senão "empate estatístico".

**Vazamento pelo teste?**
O teste histórico (2020) foi consultado em campanhas anteriores e não é confirmatório; o *holdout* 2021–2023
é a única evidência confirmatória. Nenhuma escolha usa o teste (janela e HPO usam validação).

## F. Resultados **[após a rodada]**

Ler `tables/vitorias_*`, `pareado_*`, `matriz_*`, `eventos_pareado_*`, `dinamica_*`, `fatorial_perda_*`,
`ablacao_*`. Perguntas esperadas: o modelo complexo vence em algum critério? A vantagem em eventos persiste
no *holdout* (poucos eventos ≥ 35 em 2023)? A perda ponderada ajuda a cauda ao custo do MAE? Conclusão
permitida: apenas as que o IC do *holdout* sustenta.

## G. Reprodutibilidade e validade

**Como reproduzir?** `docs/GUIA_REEXECUCAO.md`; `manifest.json` grava commit, ambiente, sementes e hashes.
**O código está correto?** Janelas alinhadas (`tests/test_window_alignment.py`), perdas e atenção contra
referências, Seq2Seq refatorado com saídas e gradientes idênticos à versão anterior
(`tests/test_seq2seq_golden.py`), 200+ testes.
**Limitações:** estação única; teste histórico já consultado; sem previsão probabilística (intervalos
conformais seriam o passo natural, Romano et al., 2019); PTS e variáveis meteorológicas indisponíveis.
