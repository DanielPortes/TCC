# Código legado (não usar como fonte de resultados)

Estes scripts geraram as campanhas exploratórias anteriores ao protocolo unificado
(`scripts/thesis/`). Foram mantidos apenas para consulta e rastreabilidade.

**Não devem ser usados como verdade** porque:

- treinavam os modelos com protocolos diferentes entre si (passo de janelas, épocas, perda,
  orçamento de HPO) e várias ablações selecionaram variantes olhando o bloco de teste;
- a HPO imputava a série inteira antes de formar as dobras (vazamento de âncoras futuras);
- parte das métricas foi catalogada com versões anteriores do código, algumas com defeitos
  já corrigidos (por exemplo, agregação por horário único e máscaras de observação).

O protocolo oficial, seus testes e a análise estatística estão em `scripts/thesis/`
(ver `docs/PROTOCOLO_EXPERIMENTAL.md`). Os scripts abaixo foram apenas realocados
(`scripts/analysis/` → `scripts/legacy/analysis/`); seus imports foram atualizados.
Resultados antigos em `runtime/reports/` continuam disponíveis, mas devem ser lidos como
"histórico exploratório".
