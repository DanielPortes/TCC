## Descricao dos dados presentes aqui: `data/new_data/dados`


Esses arquivos representam dados mais RECENTES, nao utilizados originalmente no projeto e foram obtidos posteriormente.
Por conta disso, esses nao estao organizados, tratados nem nada como e.g. `data/dados_brutos_consolidados.csv`(onde estao apenas consolidados multiplos .csv).

Esses dados presentes em `data/new_data/dados` foram obtidos a partir da fonte da FAEMG de forma mais recente, tendo assim anos mais recentes e de outras usinas.

Ainda sim, os dados assim como nao foram organizados em nem analisados(EDA), pouco se sabe da utilidade dele e deficiencias.
No entanto, fica de utilidade futura, podendo trazer mais informacoes e conhecimentos para o modelo se bem utilizados.



Primeira etapa eh: organizar esses dados por estacao e ano. excluir dados desnecessarios, repetidos ou erroneos.
Consolidar eles e em seguida realizar um EDA, e comparar com os dados utilizados atualmente nos modelos, verificar o quao interessante eles sao de fato para os modelos e seu impacto.

Note, dados de Cascata, terminavam no final de 2022, aqui voce tera mais anos recentes.
No entanto, os primeiros 4 meses de Cascata ja apresentava  uma lacuna enorme de dados faltantes(4 meses). Dificilmente qualquer imputador vai conseguir gerar dados confiaveis para longos periodos de dados como este, e modelos lstm normalmente nao lidam bem com dados faltantes e podem aprender de foram erronea com dados imputados tao longos, sendo necessario estudar mais sobre isso e elaborar uma solucao razoavel para o TCC a fim disso nao ser um problema enorme.


Eh de conhecimento que algumas colunas tem presencas de dados diferentes de outras, com procentagem diferentes. E que esses dados, mesmo que novos, podem apresentar outras grandes lacunas de dados.

outra nota, os dados estao no formato do csv e .xlsx, organizados de forma muito mal em pastas, tudo isso precisa ser consolidado e dados verificados.

.xlsx deve ser excluido e as pastas tambem reorganizadas. os dados verificados assim como as colunas.