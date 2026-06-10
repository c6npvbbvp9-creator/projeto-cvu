RELATÓRIO TÉCNICO — Construção do Modelo Preditivo de CVU

  ---
  Desafios iniciais identificados
  - CVU publicado em três sistemas distintos com nomenclaturas diferentes: ONS, CCEE e ANEEL SIGA
  — foi necessário construir um crosswalk entre os três usando correspondência fuzzy de nomes
  - Usinas fictícias (blocos DECOMP) presentes nos dados do ONS — identificadas e removidas pois
  representam penalidades de despacho, não custos reais de combustível
  - ~37% das usinas sem tipo de combustível identificado nos dados públicos — classificadas via
  CCEE Conjuntural + SIGA ANEEL + mapeamento manual para os casos restantes
  - Dados em frequências diferentes: CVU e PLD são semanais, IPCA é mensal, câmbio e commodities
  são diários — todos convertidos para semana com ancoragem W-SAT (sábado) para alinhar com o
  calendário operativo do ONS

  ---
  Identificação e seleção de variáveis

  Histórico da própria usina (89% da importância preditiva):
  - cvu_lag_1 / cvu_lag_2 / cvu_lag_4 / cvu_lag_8 / cvu_lag_26 / cvu_lag_52 — CVU defasado em 1,
  2, 4, 8, 26 e 52 semanas
  - cvu_rolling_mean_4 / cvu_rolling_mean_12 — média móvel de 4 e 12 semanas (captura tendência
  de curto e médio prazo)
  - cvu_rolling_std_4 — volatilidade recente do CVU
  - cvu_delta_1 — variação semana a semana (direção do movimento)
  - cvu_desvio_regime — quanto o CVU atual desvia da média de 12 semanas (sinaliza mudança de
  patamar contratual)
  - usina_target_enc — média histórica da usina calculada apenas sobre dados de treino
  (anti-leakage)

  Mercado e macroeconomia (~4%):
  - preco_brent / preco_gas_intl / preco_carvao — preços internacionais das commodities
  energéticas via Yahoo Finance
  - preco_combustivel_relevante — preço da commodity específica do combustível de cada usina
  - pld_semanal — PLD do submercado correspondente à usina
  - cambio_usd_brl — câmbio diário resampled para semanal
  - ipca — inflação mensal forward-filled para frequência semanal

  Hidrologia (~3%):
  - ena_bruta_pct_mlt — ENA bruta como % da média de longo termo por subsistema (< 100% =
  condição seca, maior despacho térmico)
  - ena_arm_pct_mlt — ENA armazenável como % da média de longo termo

  Identidade da usina:
  - cod_usinaplanejamento / id_subsistema_enc / tipo_combustivel_enc — codificações ordinais

  ---
  Decisões metodológicas
  - Separação temporal estrita: treino 2005–2024, validação 2025, teste 2026 — sem vazamento de
  dados futuros
  - Target encoding da usina calculado exclusivamente sobre o treino para evitar leakage
  - CVU zero substituído pela mediana histórica da usina com flag indicador (flag_cvu_zero)
  - Usinas com CVU < R$10/MWh excluídas do cálculo de MAPE (denominador muito pequeno distorcea
  métrica — usinas nucleares com CVU ~R$15-30/MWh)

  ---
  Evolução da acurácia ao longo do desenvolvimento

  ┌───────────────────────────────────┬────────────────┬────────────┐
  │             Iteração              │ MAPE Validação │ MAPE Teste │
  ├───────────────────────────────────┼────────────────┼────────────┤
  │ Baseline (3 anos de dados)        │ 9,08%          │ 14,04%     │
  ├───────────────────────────────────┼────────────────┼────────────┤
  │ + Histórico 2005–2024             │ 6,42%          │ 8,23%      │
  ├───────────────────────────────────┼────────────────┼────────────┤
  │ + PLD histórico (99,7% cobertura) │ 6,42%          │ 8,23%      │
  ├───────────────────────────────────┼────────────────┼────────────┤
  │ + Remoção de usinas fictícias     │ 6,17%          │ 7,65%      │
  ├───────────────────────────────────┼────────────────┼────────────┤
  │ + Médias móveis e lags adicionais │ 6,10%          │ 7,19%      │
  ├───────────────────────────────────┼────────────────┼────────────┤
  │ + Ensemble XGBoost + LightGBM     │ 5,98%          │ 6,80%      │
  ├───────────────────────────────────┼────────────────┼────────────┤
  │ + Features de regime e delta      │ 5,98%          │ 6,52%      │
  ├───────────────────────────────────┼────────────────┼────────────┤
  │ + ENA hidrológica                 │ 5,80%          │ 6,82%      │
  └───────────────────────────────────┴────────────────┴────────────┘
  Arquitetura do modelo
  - Ensemble de dois algoritmos de gradient boosting: XGBoost + LightGBM com pesos iguais (50/50)
  - A combinação foi escolhida porque os dois modelos cometem erros em conjuntos diferentes de
  usinas — a média cancela parte dos erros individuais
  - Early stopping em 50 rounds sobre o RMSE de validação para evitar overfitting
