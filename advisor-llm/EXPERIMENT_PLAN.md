# Contrato Model 1 e protocolo experimental

## M0 — linha de base e contrato

O commit-base desta migração é `5b6666b2580dd748782b8d9d2ac5538f128b5c2d`.
Ele representa o contrato A2 anterior; **não** é uma implementação parcial do
Modelo 1. O arquivo `analysis/model1_m0_baseline_golden.json` contém apenas
assinaturas compactas, reproduzíveis e offline de 90 trajetórias gratuitas
(Fixed, Uniform e Heurística) para detectar regressões não intencionais. Ele
não contém perfis canônicos, respostas de modelos, nem dados privados do User.

O contrato Model 1 abaixo está implementado; cada cláusula é coberta por testes
executáveis da suíte.

### Contrato fechado

- **A1--A9:** somente preferências articuladas entram na expectativa; features
  não articuladas usam prior uniforme no domínio; PROCESS preserva sua
  triagem; CHOOSE usa limites robustos contra `K`; reabertura exige evidência
  efetiva da obra, não apenas uma nova preferência; ações não autoencadeiam;
  Guide divulga sem incorporar; Query é finita e devolve iniciativa ao User.
- **F1--F4:** capacidade privada `B_i` é geométrica, média 24; a disposição
  começa em 1 e é `max(0, 1 - n_t/B_i)` com aritmética racional; depois do
  primeiro PROCESS de um bloco, a continuação acontece sse `d_k < W_i`; nada
  disso entra no contexto do Advisor.
- **Z1--Z4:** com `W_i=0`, nenhuma nova interação cognitiva ocorre. Apenas uma
  decisão forçada sobre evidência já incorporada pode concluir o episódio, e o
  gate fica registrado no trace privado.
- **R1:** os sorteios de continuação e abandono usam streams independentes.
- **D1--D2:** ITEM_DETAIL é comum e determinístico nos braços principais; sua
  mensagem visível identifica obra, feature e valor canônico.
- **S1:** o User pode selecionar zero, uma ou várias obras; não há teto de
  cardinalidade artificial.
- **M1--M4:** a métrica principal é Correct Completion Só Robusta; qualidade
  por obra, arrependimento, escolhas forçadas e no-choice são separados;
  estratos de atenção usam pesos pós-estratificados fixados em 0,318 / 0,351 /
  0,331; NO_ADVISOR é somente auxiliar.
- **P1--P2:** dados privados não chegam a nenhum papel do Advisor e snapshots
  separam verdade do ambiente de configuração de política.
- **M6:** `ALWAYS_SILENT` é o controle principal justo: recebe o mesmo ambiente
  e as mesmas oportunidades de iniciativa, mas sempre devolve a vez ao User.
  `NO_ADVISOR` permanece auxiliar.

## M1 — função pura da Arquitetura A

`user.architecture_a.architecture_a_scores` é a função pura da Arquitetura A.
Para cada feature, retorna `S_L`, `S_U` e `S_E` em unidades inteiras de
`1/144`:

- feature articulada e valor conhecido: match ou mismatch exato em todos os
  três escores;
- feature articulada com valor ausente, `unknown` ou `unresolved`: intervalo
  `[0, 12]` e expectativa uniforme `12 / |domínio|`;
- feature não articulada, mesmo com valor de obra conhecido: o User ainda não
  consegue usar sua preferência latente naquela dimensão; portanto mantém
  `[0, 12]` e a mesma expectativa uniforme.

Quando as doze features estão articuladas, `S_E`, `S_L` e `S_U` reproduzem,
respectivamente, `perceived_utility_score` e os limites de escolha do contrato
A2.

## M2 — ligação da Arquitetura A ao User

A função pura está ligada ao User, sem expor qualquer escore ao Advisor:

- PROCESS incorpora a evidência e articula os seus valores efetivos antes de
  aplicar triagem. Assim, a obra processada é avaliada com a preferência que
  ela própria tornou utilizável.
- ASK também articula a dimensão respondida, atualizando escores percebidos,
  mas uma preferência nova sozinha não chama `evaluate_book`; portanto não
  reabre uma obra `SET_ASIDE`.
- Triagem é `S_E > 54` ou `S_L > 12K`; CHOOSE usa `S_L/S_U` contra `12K`.
  Esses são os mesmos limites do modelo anterior quando tudo já está
  articulado.
- Evidência efetiva posterior pode reavaliar e reabrir uma obra, inclusive
  depois de rejeição forçada, somente se as regras de reentrada e triagem
  realmente a promoverem.
- A passagem continua a avaliar todos os candidatos e pode selecionar zero,
  uma ou várias obras.

As trajetórias sintéticas que diferem do A2 estão registradas em
`analysis/model1_m2_synthetic_golden.json`: PROCESS que articula antes da
triagem; ASK sem reentrada; nova evidência que reabre; e duas aceitações
robustas na mesma passagem.

## M3 — Item Detail comum

O caminho principal não consulta LLM para `ITEM_DETAIL`. Quando CHOOSE abre um
pedido genérico do User, o ambiente calcula `D_eff` e seleciona a primeira
feature válida na ordem de `FEATURE_DOMAINS`. A regra é idêntica para LLM,
Fixed, Uniform, Heurística e Always Silent; portanto não consome RNG nem cria
custo de política. O trace registra `COMMON_ITEM_DETAIL_RULE`, domínio e
feature escolhida. `item_detail_specialist_ablation=True` é a única forma de
reativar o especialista LLM, exclusivamente para uma ablação explícita.

O Planner não escolhe nem anuncia detalhes: descreve que o parâmetro é
resolvido pela regra determinística do ambiente.

## M4 — Exaustão de atenção

Não se inicia uma interação quando não resta uma unidade cognitiva completa;
por isso o contador nunca excede o orçamento privado congelado.

Com `W=0`, não há PROCESS, ASK/resposta, Guide, Query, Item Detail nem nova
oportunidade do Advisor. A única exceção é a decisão forçada sobre candidatos
já shortlisted, usando exclusivamente evidência já incorporada. Disclosures de
Guide ainda pendentes permanecem em Δ: não são incorporados ao abrir CHOOSE
sem atenção.

## M5 — Fadiga individual

Cada realização privada do User congela `attention_budget_quantile=q_i` e
`attention_budget=B_i`, com distribuição geométrica de média 24:
`F(b)=1-(23/24)^b`. A disposição é recalculada por aritmética racional como
`search_willingness=max(0, 1-cognitive_units/attention_budget)`. Nas três
réplicas de um mesmo request, T1 (`B≤9`), T2 (`10≤B≤26`) e T3 (`B≥27`) são
atribuídos por uma permutação determinística. O primeiro PROCESS do bloco é
garantido; os seguintes usam o stream privado de continuação e a condição
estrita `continuation_draw < search_willingness`. Abandono usa stream privado
separado. Quantil, capacidade, disposição e draws são removidos de qualquer
contexto ou HTML do Advisor.

## M7 — Paridade com referência independente

`analysis/arch_a_reference/` contém uma cópia mínima e versionada do núcleo
determinístico da Arquitetura A. Ela não importa módulos de produção: replica
os domínios, `S_L/S_U/S_E`, a distribuição geométrica de `B`, o ledger `n/B`
e o stream de continuação. A âncora é o commit-base
`5b6666b2580dd748782b8d9d2ac5538f128b5c2d` e a assinatura M0 correspondente.

`scripts/check_arch_a_parity.py --check` compara a referência e a produção
célula a célula para `B={1,2,9,10,24,26,27,54}`, seeds 42/43/44 e os braços
determinísticos Always Silent, Fixed e Heurística. Para Fixed/Heurística, a
grade aplica a sequência documentada de classes de ação para validar a
semântica de estado e custos; seus seletores continuam com testes próprios.
Uma divergência, ou uma assinatura congelada desatualizada, é falha de
paridade.

## M8 — Streams privados independentes

Os streams privados são nomeados `process_continuation:v1` e
`abandonment:v1`. Cada draw efetivo — inclusive uma continuação determinística
com draw nulo em `W=0` — é registrado somente em
`private_random_draw_history`, com stream, índice contínuo, draw, unidades
cognitivas acumuladas e resultado. Esse ledger é vedado ao Advisor e removido
do HTML; ele existe apenas para replay/auditoria offline.

O relatório congelado `analysis/arch_a_reference/m8_stream_distribution_report.json`
compara esses streams com o stream compartilhado do commit-base. As duas
famílias permanecem uniformes marginalmente; a propriedade relevante é a taxa
de deslocamento: uma decisão de abandono desloca a continuação no legado e
nunca a desloca no Model 1. Como o ledger privado e as sementes de streams
mudaram, goldens de trajetória do commit-base não são byte-idênticos e só
servem como diagnóstico, não como oracle de replay.

## M9 — Métricas robustas

O resultado primário é `CORRECT_COMPLETION_ROBUST_ONLY`: sessão `CHOSEN`, com
ao menos uma obra escolhida, todas corretas pela utilidade canônica offline e
todas aceitas de forma robusta. `CORRECT_COMPLETION_TOTAL` usa a mesma regra
de corretude, mas permite uma escolha forçada. Nenhuma dessas métricas entra
no contexto do Advisor.

Cada run também registra precisão, regret médio/máximo em relação à melhor obra
canonicamente elegível, primeira e escolhas subsequentes, corretude das
forçadas, cardinalidade, qualidade da lista e uma classificação de no-choice.
Quando o limiar `K` foi observado no trace ou está disponível no episódio
congelado, no-choice é classificado como apropriado ou oportunidade perdida;
caso contrário fica explicitamente não observado, sem inferência.

O agregado registra exaustão, desengajamento, horizonte, pausas, PROCESS,
shortlists e turnos do Advisor. Para uma condição exclusivamente
`LLM_ADVISOR_POLICY` com episódios congelados em T1/T2/T3, reporta também as
taxas de completion correta com pós-estratificação fixa: T1=0,318, T2=0,351 e
T3=0,331. Se faltar um estrato, a estimativa ponderada fica indisponível; ela
nunca é calculada a partir de smoke não estratificado.

## M10 — Privacidade, snapshots e traces

Todo episódio e run Model 1 usa `schema_version=2` e o snapshot declara
`simulation_contract=MODEL1_V1`. Artefatos de versões anteriores são rejeitados
explicitamente: não podem ser retomados, comparados ou reinterpretados como
execuções Model 1.

O `environment_version` congela o ambiente compartilhado: a verdade canônica das
obras e todos os determinantes do extractor de contexto da query que produz o Q0
público (prompt, schema por feature derivado de `FEATURE_DOMAINS`, modelo,
provider e opções da tarefa, protocolo de tentativas e as duas linhas de
validação). O inventário fecha transitivamente os imports locais que decidem
conteúdo; `config` e `llm_client` só ficam fora por exclusão explícita, pois
suas opções e o provider já são registrados como dados. Planner, Guide e Item
Detail ficam fora, como política. Um Q0 congelado ou um ledger de outro
`environment_version` não é reutilizado.

A única exceção é uma equivalência certificada. `scripts/certify_query_context_equivalence.py`
prova offline, sem chamar provider, que episódios e runs preservados continuam
válidos sob o schema por feature do extractor:
- o código difere da revisão gravada só numa lista fechada de arquivos (repor as
  versões gravadas reproduz o `source_sha256` registrado);
- em `query_context.py`, só `QUERY_CONTEXT_SCHEMA` mudou;
- a configuração é idêntica, exceto as identidades;
- cada Q0 gravado é reextraído offline com requisições que diferem só nesse
  schema e com conteúdo público idêntico.

O certificado é selado e acrescentado (append-only) em
`<saída>/environment_equivalence.jsonl`, com os hashes de cada arquivo
preservado e as identidades de hoje (ambiente, código e política). O runner,
com `--resume`, aceita um artefato preservado só por um certificado que cubra
exatamente aquele arquivo e as identidades atuais; qualquer divergência
posterior o invalida. Não há flag de migração genérica: alteração de ambiente,
política, modelo, opções ou transporte exige uma campanha nova.

O contexto de qualquer papel do Advisor é protegido recursivamente. Além dos
campos privados já nomeados, a guarda rejeita os símbolos `B`, `W`, `K`,
`lambda`/`λ`, `pi`/`π`, prior não articulado, quantis, nomes de streams,
draws e índices de streams privados. Índices públicos de parâmetros de uma
Action Card continuam permitidos; não representam uma realização do User.

O JSON completo do run é o trace privado de replay/auditoria. O HTML é uma
projeção pública separada desse trace: remove recursivamente os campos e nomes
de streams privados antes de renderizar. Testes metamórficos com duas
realizações privadas distintas exigem bytes idênticos no contexto até a primeira
divergência pública, como uma preferência efetivamente revelada.

## Status

Goodreads, LibraryThing e Reddit/SuggestMeABook são as fontes de requests,
congeladas em `datasets/<fonte>/`: `posts/` com o acervo bruto, `profiles/`
quando há perfil utilizável, `development.jsonl` e `test.jsonl`. Cada fonte tem
10 requests de development e 30 de test. O perfil de leitura entra somente na
inicialização privada do User (`PROFILE_LINKED`); sem perfil utilizável o
request é `QUERY_ONLY`.

Development serve para validar a simulação, as ações, os prompts e os
artefatos, e para ajustar texto e política sem regras específicas por fonte. Não
sustenta inferência estatística, comparação entre fontes ou alegação causal
final. Test permanece congelado e nunca motiva alteração.

O próximo piloto usa a arquitetura A2 de `LLM_ADVISOR_POLICY`, sem memória. Cada request terá três seeds pareadas. A execução prepara episódios congelados e registra o ledger lazy de respostas dos Recommenders.

## Unidade e condições

- Unidade inferencial: um request de recomendação; seeds são repetições pareadas, não novos requests.
- Histórico de leitura é uma condição do request, não requisito de elegibilidade.
- A preferência latente do User é simulada no início do episódio. Dimensões são independentes por decisão explícita do projeto; essa limitação permanece mesmo ao escalar fontes.
- O Advisor nunca envia mensagem diretamente a um Recommender.
- O Advisor recebe somente contexto público: query, constraints explícitas, preferências reveladas, evidência visível, feedback categórico das obras e contagens públicas de interação.
- Preferências latentes, utilidades, reserva de aceitação, draws, seeds, fadiga e fatos bibliográficos ainda não revelados não chegam ao selector.

## Ações da política

As únicas ações visíveis selecionáveis são:

1. `STAY_SILENT`: devolve a iniciativa para o User processar a informação existente.
2. `PREFERENCE_ELICITATION`: pergunta uma macrofeature canônica. A resposta revela somente a preferência pública do User, preserva a fila e não divulga nem incorpora fato de obra. Uma resposta nova devolve uma oportunidade normal ao Advisor; uma repetida devolve a iniciativa ao User.
3. `GUIDED_REVIEW`: reorganiza, usando somente informação pública, a fila elegível. Para cada obra cujo domínio de divulgação não está vazio, divulga exatamente uma feature canônica escolhida pela política. A divulgação entra em Δ, mas não é incorporada como evidência pelo User até que a obra seja efetivamente processada. Guide não concede permissão de `PROCESS` e não altera utilidade, status ou preferência.
4. `QUERY_REFORMULATION`: envia uma chave finita `Q(feature=preferência pública exata)`. `Q0` é preparado uma vez no início; depois há no máximo uma chave por feature revelada de modo exato e ainda não incorporada por Q0 ou por Query anterior. A Query preserva a fila e devolve a iniciativa ao User; candidatos retornados, se houver, são incorporados pelo ambiente. No cenário atual, a Query está retirada de todos os braços (`ADVISOR_QUERY_REFORMULATION_ENABLED=False`).
5. `ENDORSE_BOOK`: book talk do bibliotecário sobre uma obra ainda não vista. Só está disponível para obra elegível cuja descrição pública (claim de Recommender ou fato canônico já divulgado) já mostra uma preferência revelada do User. Coloca a obra no início da fila e divulga todos os fatos canônicos ainda não divulgados dela; o User os incorpora ao processar a obra. Custa uma unidade de interação e devolve a iniciativa ao User.

`CONSTRAINT_FILTER`, profiling, integração de respostas e aplicação de preferência já revelada são operações do ambiente, não ações selecionáveis. `ITEM_DETAIL` é iniciado genericamente pelo User durante `CHOOSE`; o ambiente fixa a obra e aplica a primeira feature ainda efetiva de `D_eff` em ordem canônica.

Toda ação visível normal retorna a iniciativa ao User. Não há pipeline fixo, nem autoencadeamento de ações do Advisor.

## User, processamento e escolha

- `PROCESS` move cada obra entre `UNPROCESSED`, `SHORTLISTED` e `SET_ASIDE` usando evidência visível ao User.
- `PROCESS` incorpora fatos canônicos pendentes que já foram divulgados por Guide ou `ENDORSE_BOOK` e somente então atualiza a evidência da obra.
- `ITEM_DETAIL` é uma solicitação genérica do User ao Advisor-bibliotecário sobre uma obra já fixada em `CHOOSE`. O ambiente escolhe deterministicamente a primeira feature de `D_eff`; cada feature só pode ser respondida uma vez para a obra, e a sequência continua apenas enquanto a decisão permanecer incerta.
- Cada episódio possui uma única reserva de aceitação, congelada entre políticas pareadas. A mesma evidência e utilidade geram a mesma decisão.
- A escolha percorre todas as obras shortlisted; o User pode escolher zero, uma ou várias.
- Reformulação preserva fadiga, esforço, preferências reveladas, evidência visível, identidade semântica e shortlists. Uma obra repetida reutiliza seu estado.

## Parâmetros estruturais

Os valores em `USER_BEHAVIOR_PARAMETERS` são cenários de simulação, não estimativas humanas. O cenário-base usa `episode_horizon_steps=45`, `abandonment_reference_steps=70` e escala de abandono 1. A capacidade de atenção é privada e geométrica, com média 24, conforme M5. O horizonte encerra a execução; a referência de abandono só normaliza a probabilidade de abandono.

O cenário-base é o de User impaciente, com dois limites fixados no commit `5b6d9225c` (`None` desativa um limite):

- A, `max_consecutive_preference_questions=6`: o User abandona quando o Advisor faz mais uma pergunta depois de seis perguntas seguidas sem Guide, book talk ou Query. O cenário anterior usava 8, o teto de paciência mais restritivo publicado entre simuladores de CRS.
- B, `max_consecutive_unproductive_books=3`: o User abandona, em vez de processar mais uma obra, depois de três obras novas seguidas que não entraram na shortlist. Uma obra shortlisted zera a contagem, porque cansa a leitura improdutiva, não a leitura em si. O cenário anterior usava 5, a condição de lista pequena de Bollen et al. (2010). Esse B não é a capacidade de atenção `B_i` de M5.

Os dois limites só são verificados no momento em que seriam ultrapassados (A antes de uma `PREFERENCE_ELICITATION`, B antes de um `PROCESS`) e não entram em nenhum contexto do Advisor. Reduzir A ou B, portanto, só antecipa o fim da sessão: a sessão reduzida é um prefixo da sessão do cenário-base, terminada em abandono. Por isso um cenário que apenas reduz A ou B pode ser executado por replay: `--llm-mode replay` sobre os mesmos episódios congelados e as respostas gravadas no cenário-base, com o valor reduzido em `USER_BEHAVIOR_PARAMETERS` e `--user-behavior-from-config`. Uma requisição ausente interrompe o replay (`LlmReplayError`). Qualquer outro cenário, inclusive aumentar A ou B, continua exigindo novos episódios congelados.

A LibraryThing também tem o cenário B = 2, executado desse modo em `results/development_librarything_d_b2` e `results/test_final/librarything_b2`: as 600 sessões reproduziram a previsão offline e nenhuma chamada nova foi paga.

## Arquitetura A2 e custos

- A2 executa `Planner → Guide specialist` quando o Planner escolhe `GUIDED_REVIEW`. O Planner escolhe a ação e, para Guide, uma intenção de alto nível; o especialista escolhe as features. A ordem do Guide segue a projeção pública determinística: número decrescente de preferências reveladas casadas, com empate pela ordem elegível. `ITEM_DETAIL` é iniciado pelo User e usa a primeira feature válida de `D_eff` na ordem canônica, igualmente para todos os braços principais. O especialista LLM de detalhe existe apenas sob a flag explícita de ablação.
- Nenhum desses papéis recebe preferência latente, reserva, `K`, atenção numérica, draws, seeds ou fatos canônicos não permitidos pelo seu contexto público.
- O custo do ato de política (Planner, Guide specialist ou Item Detail specialist) é separado do custo ambiental compartilhado. Uma chave Query lazy materializa Recommenders, extração, perfil e constraints no máximo uma vez; todos os braços que a consomem registram o uso, sem atribuir o custo integral apenas ao primeiro braço.

## Métricas do piloto

O piloto reporta, sem consolidar tudo em uma única métrica:

- completion e status terminal;
- utilidade percebida e completa das escolhas;
- esforço, passos, palavras visíveis e fadiga final;
- ações, oportunidades, seleções forçadas e discricionárias;
- perguntas, Guides, Queries finitas e Item Details iniciados pelo User;
- estado final das obras;
- invalidez e fallback por papel da política;
- chamadas, tokens, latência, custo por papel da política e custo ambiental compartilhado.

## Memória

Memória não faz parte deste piloto e não existe no runtime atual. Ela só será redesenhada depois que a política sem memória, suas ações e métricas estiverem estáveis. A futura implementação deverá usar apenas informação pública, isolar requests e ser avaliada em experimento separado.

## Próxima execução

Os splits congelados entram diretamente no runner, convertidos em memória, sem
cópias nem arquivos intermediários. `PROFILE_LINKED` deriva o histórico canônico
somente do `profile_path` referenciado; `QUERY_ONLY` tem histórico vazio.

Os três manifests de development estão congelados em `manifests/development/`
(`goodreads.json`, `librarything.json`, `suggestmeabook.json`). Cada um usa o
split inteiro (10 requests, na ordem do arquivo, seleção
`complete_frozen_split`), seeds 42, 43 e 44 e `planned_episodes=30`, e registra
fonte, split, SHA-256 do split e SHA-256 dos perfis usados. Foram criados com:

```bash
uv run python scripts/create_experiment_manifest.py --dataset-root datasets/<fonte> --split development --size 10 --output manifests/development/<fonte>.json
```

Antes de uma campanha nova, `scripts/probe_query_context_schema_provider.py`
faz uma única chamada gravada ao extractor, sem segunda tentativa nem retry do
SDK, e relata se o provider aceitou o schema, a saída, o finish reason, tokens e
custo.

Antes de executar, `--preflight` valida offline manifest, split, perfis e hashes
pelo mesmo caminho do runner e para antes de preparar qualquer Q0 ou escrever a
saída. Qualquer divergência é recusada. Cada fonte roda separadamente os cinco
braços pareados no mesmo Q0 e no mesmo ledger (`LLM_ADVISOR_POLICY`,
`ALWAYS_SILENT`, `FIXED_PRIORITY_POLICY`, `UNIFORM_ACTION_POLICY` e
`HEURISTIC_ACTION_POLICY`), sem argumentos de memória, com `--llm-mode record`
e trace; response store e ledger ficam dentro da saída da fonte (acrescentar
`--preflight` a cada comando para a validação offline):

Na primeira campanha de um `environment_version` novo, o gate
`freeze_development_q0.py` extrai um Q0 por pedido antes de materializar
Recommenders, livros, User ou qualquer política. Cada artefato é selado por
manifest, ambiente, fonte e conteúdo do Q0; qualquer artefato existente,
inclusive um desacordo humano ou uma falha de extração, impede reextração sob a
mesma identidade. O manifest declara `q0_review_mode: record_only`: a revisão
humana muda um Q0 válido de `PENDING` para `APPROVED` ou `REJECTED`, e ambos
entram na campanha. `REJECTED` significa `HUMAN_DISAGREEMENT`, nunca aprovação
implícita. `PENDING` bloqueia sempre. A campanha recebe esse conjunto por
`--frozen-q0-dir`, valida o conjunto inteiro antes de seu primeiro episódio e
nunca chama o extractor.
O hash do conjunto fica registrado em `status.json` e é exigido em todo
`--resume`; `--frozen-episodes-dir` é incompatível com esse modo.
O `review` e a nota de cada artefato também ficam congelados no hash do conjunto:
não podem ser editados depois do início da campanha.

Se as duas tentativas do extractor não produzirem um Q0 semanticamente válido,
o gate grava um contexto vazio determinístico com `review: EXTRACTION_FAILURE`.
Ele entra na campanha como falha de extração diagnosticada, sem edição humana e
sem exclusão do pedido. Essa falha é terminal para a identidade do Q0:
`--resume` e `--overwrite` não podem reamostrar o Q0. Conteúdo ausente,
truncado, JSON inválido e saída fora do schema estrito são falhas técnicas
retomáveis. Qualquer tentativa que alcance o schema, mas viole uma regra
semântica do extractor, torna o Q0 terminal mesmo que a outra tentativa tenha
falha técnica. Corrigir a semântica do extractor requer uma nova raiz de saída e
uma nova rodada de `ALWAYS_SILENT`.
Uma raiz nova após `SEMANTIC_Q0` só é legítima quando a correção mudou o
`environment_version`; trocar apenas o diretório para reamostrar não é permitido.

`revealed_preference_evidence` e a evidência por valor excluído permanecem no
artefato Q0 para revisão e hash, mas não integram o request interno do User nem
o contexto do Advisor.

As definições operacionais das features são compartilhadas pelo extractor de
Q0, pelo profiler de livros e pelo extractor de características visíveis das
recomendações. Alterar essas definições invalida o ambiente e a chave de cache
de enrichment; não altera o lookup bibliográfico.

```bash
# Defina uma raiz nova, associada ao commit que contém a mudança de ambiente.
CAMPAIGN=results/development_clean_<commit>
# Execute o bloco uma vez para cada fonte: goodreads, librarything, suggestmeabook.
SOURCE=goodreads

# 1. Extraia os Q0; a revisão humana muda cada Q0 válido para APPROVED ou REJECTED.
# PENDING bloqueia. EXTRACTION_FAILURE já contém o fallback vazio determinístico.
uv run python scripts/freeze_development_q0.py --manifest manifests/development/${SOURCE}.json --output-dir ${CAMPAIGN}/${SOURCE}/frozen_q0 --llm-provider openrouter --llm-response-dir ${CAMPAIGN}/${SOURCE}/q0_gate_responses

# 2. Uma única execução completa, usando o conjunto inteiro de Q0 congelados.
uv run python scripts/run_experiment.py --manifest manifests/development/${SOURCE}.json --policies LLM_ADVISOR_POLICY ALWAYS_SILENT FIXED_PRIORITY_POLICY UNIFORM_ACTION_POLICY HEURISTIC_ACTION_POLICY --llm-provider openrouter --llm-mode record --llm-response-dir ${CAMPAIGN}/${SOURCE}/llm_responses --recommender-response-ledger ${CAMPAIGN}/${SOURCE}/recommender_ledger --output-dir ${CAMPAIGN}/${SOURCE} --frozen-q0-dir ${CAMPAIGN}/${SOURCE}/frozen_q0 --trace

# 3. Conferência offline: cada episódio deve reproduzir o Q0 congelado.
uv run python scripts/audit_development_query_context.py --output-dir ${CAMPAIGN}/${SOURCE} --output ${CAMPAIGN}/${SOURCE}/query_context_audit.json --frozen-q0-dir ${CAMPAIGN}/${SOURCE}/frozen_q0
```

Os resultados ficam em `results/`, ignorado pelo Git: são saídas de experimento,
não código, e não alteram a revisão registrada em `code_revision`. Execuções
com `--llm-mode record` devem permanecer no mesmo caminho absoluto até o fim do
replay ou da auditoria, porque o escopo das respostas gravadas na execução
deriva do caminho absoluto do episódio. O braço principal de silêncio (M6)
chama-se `ALWAYS_SILENT`: é o identificador aceito por `--policies`.

Inspecionar traces e métricas antes de qualquer ajuste de prompt, parâmetros ou reintrodução de memória. Os 90 requests de test só são executados depois que os ajustes feitos em development estiverem congelados.

Depois da rodada automática que aplica o contrato de constraint e o reasoning do
extractor de Q0, não haverá novo ajuste de prompt no development. A análise é
pré-declarada em dois painéis: o painel completo e o subconjunto em que humano e
extractor concordam. `summary.json` registra os IDs de `HUMAN_DISAGREEMENT` e
`EXTRACTION_FAILURE`, além das métricas por política nos dois painéis. A mesma
regra vale para development e test. Execuções com `--frozen-episodes-dir` não
gravam os painéis no próprio `summary.json`: os IDs vêm do `summary.json` da
campanha que gerou os episódios, e as métricas por painel são calculadas na
análise offline.

### Ciclo de tuning Advisor-only

Depois de uma campanha de cinco braços concluída, um ajuste que altere apenas
o Advisor pode ser avaliado contra os mesmos episódios congelados. Esse ciclo
não substitui a campanha-pai: usa uma raiz nova, executa somente
`LLM_ADVISOR_POLICY` e combina esse braço novo com os quatro baselines e o LLM
antigo da raiz-pai apenas na análise offline. Antes de concluir uma melhoria,
o ciclo deve cobrir todos os 90 episódios do Advisor; subconjuntos servem só
para diagnóstico rápido, não como evidência final.

O commit que introduz a infraestrutura de tuning precisa ser revisado e
registrado como `TUNING_BASE`. Entre a campanha-pai e essa base só a
infraestrutura revisada ou módulos de política já permitidos pela lista
congelada naquela base podem mudar; depois da base, apenas os módulos de
política do Advisor permitidos pela lista congelada naquele commit podem mudar.
Qualquer alteração de ambiente, Q0, User, Recommender ou código compartilhado
exige uma nova campanha de cinco braços.

Exceção estreita: `src/experiment/runner.py` pode fazer parte da infraestrutura
revisada apenas para registrar e aplicar um override selado de modelo da
política. Sem esse override, o runner mantém a seleção de política e a
configuração dos runs normais inalteradas.

```bash
PARENT=results/development_one_shot_<commit-pai>/<fonte>
CHILD=results/development_tuning_<commit-atual>/<fonte>
TUNING_BASE=<commit-revisado-da-infraestrutura>

# A cópia é obrigatória e deve permanecer dentro da raiz nova.
mkdir -p "${CHILD}"
cp -R "${PARENT}/recommender_ledger" "${CHILD}/recommender_ledger"

uv run python scripts/run_experiment.py \
  --manifest manifests/development/<fonte>.json \
  --policies LLM_ADVISOR_POLICY \
  --llm-provider openrouter \
  --llm-mode record \
  --llm-response-dir "${CHILD}/llm_responses" \
  --recommender-response-ledger "${CHILD}/recommender_ledger" \
  --output-dir "${CHILD}" \
  --frozen-episodes-dir "${PARENT}/episodes" \
  --tuning-parent-dir "${PARENT}" \
  --tuning-cycle 1 \
  --tuning-base-revision "${TUNING_BASE}"

uv run python scripts/analyze_development_campaign.py \
  --output-dir "${CHILD}" \
  --output "${CHILD}/offline_diagnostics.json"
```

O preflight e todo `--resume` precisam repetir os argumentos de tuning e
o mesmo ledger. A raiz do ciclo fica selada com a identidade, os hashes do
manifest, Q0, episódios e ledger da campanha-pai; não pode receber baselines
nem uma invocação comum do runner.

Uma ablação de modelo da política usa `--tuning-policy-model <modelo>`. Ela
altera somente o Planner e o Guide specialist do `LLM_ADVISOR_POLICY`; Query
Reformulation e Item Detail continuam no modelo congelado do episódio. O
identificador do modelo é selado na identidade do ciclo, registrado na
configuração de cada run e deve ser repetido no preflight e em todo `--resume`.

## Ablação e sensibilidade por simulação offline

A ablação de ações e a varredura de A e B são simulações offline, não execuções
do LLM. O simulador (`analysis/offline_replay/replay.py`, comandos `validate`,
`ablation` e `sensitivity`) reexecuta o ambiente e os baselines com o código
atual e, para `LLM_ADVISOR_POLICY`, repete a decisão gravada enquanto o estado
público da decisão coincide com o da gravação e a ação gravada continua
disponível. Quando a sessão diverge, porque uma ação foi
retirada ou um limite mudou, as decisões seguintes vêm da rubrica pública de
decisão do prompt do Planner, implementada em código; o Guide usa a ordem do
ambiente e a regra de escolha de features do prompt do especialista. Nenhuma
chamada de LLM é feita. A ablação retira uma ação das ações válidas do LLM ou
deixa apenas uma.

Antes de qualquer variante, o simulador precisa reproduzir todas as execuções
reais da fonte, com o mesmo resultado robusto e a mesma sequência de ações; no
cenário-base, ele reproduz as 1.800 execuções de development e test das três
fontes. Cada
resultado de variante é relatado como simulação, junto com o número de sessões
do LLM que saíram da gravação. Reduções de A ou B não tiram nenhuma sessão da
gravação e coincidem com o replay real; aumentos de A ou B e ablações são
estimativas.
