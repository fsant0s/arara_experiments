# Referência independente da Arquitetura A

Esta pasta congela uma implementação mínima, somente com biblioteca padrão,
do núcleo determinístico do Model 1. Ela não importa `src/` e não chama
provedores. Seu propósito é detectar divergências na produção antes de M8.

O contrato está ancorado no commit-base
`5b6666b2580dd748782b8d9d2ac5538f128b5c2d`, cuja assinatura histórica está
em `analysis/model1_m0_baseline_golden.json`. A referência versiona:

- os 12 domínios de feature e os escores `S_L`, `S_U`, `S_E` da Arquitetura A;
- a lei geométrica de capacidade, com média 24;
- o ledger inteiro `n`, a disposição exata `W = 1 - n/B` e os gates;
- o stream de continuação por `user_realization_key`.

As assinaturas cobrem `B ∈ {1, 2, 9, 10, 24, 26, 27, 54}`, seeds 42--44 e
os três braços determinísticos `ALWAYS_SILENT`, `FIXED_PRIORITY_POLICY` e
`HEURISTIC_ACTION_POLICY`. Para os dois últimos, a paridade é condicional à
sequência documentada de classes de ação: ela verifica o efeito de cada custo
permitido no User. A seleção de ação de Fixed/Heurística permanece coberta
por seus testes próprios; esta referência não tenta duplicar políticas.

`scripts/check_arch_a_parity.py --check` compara produção e referência célula
a célula. Qualquer diferença ou uma assinatura congelada desatualizada retorna
código não zero: M8 não deve começar enquanto esse comando falhar.
