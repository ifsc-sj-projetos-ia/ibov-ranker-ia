# Relatório — ibov-ranker-ia

*Projeto Prático de IA · ICD / ADS · IFSC*

## 1. Escopo

**Objetivo:** construir um protótipo que (a) estima, para cada ação do Ibovespa, a probabilidade de ela superar o índice nos próximos 21 pregões, (b) explica essa estimativa e (c) analisa o risco de uma carteira informada pelo usuário.

**Dentro do escopo (MVP):**
- Ações da composição atual do Ibovespa (88 tickers), com dados diários desde 2010.
- Features exclusivamente técnicas (preço e volume), sem dados fundamentalistas.
- Classificação binária com horizonte fixo de 21 pregões.
- Interface local em Streamlit e notebook reprodutível no Colab.

**Fora do escopo:**
- Execução de ordens ou integração com corretoras.
- Dados intradiários, fundamentos, notícias ou sentimento.
- Outras bolsas. A arquitetura permite incluí-las trocando o universo e o benchmark na configuração, mas isso não foi avaliado.
- Recomendação personalizada (*suitability*).

## 2. Requisitos funcionais

| ID | Requisito | Onde |
|---|---|---|
| RF01 | Baixar e armazenar em cache preços ajustados das ações e do Ibovespa | `ingest/prices.py` |
| RF02 | Baixar CDI e Selic do Banco Central | `ingest/bcb.py` |
| RF03 | Calcular features técnicas sem usar informação futura | `features/`, `tests/test_no_lookahead.py` |
| RF04 | Treinar e avaliar modelos com validação temporal (walk-forward com embargo) e holdout | `models/train.py` |
| RF05 | Comparar o modelo com baselines (aleatório, momentum, regressão logística) | `models/zoo.py` |
| RF06 | Rodar um backtest da estratégia com custos de transação | `models/backtest.py` |
| RF07 | Gerar o ranking atual com sinal (Favorável / Neutro / Desfavorável) | `models/predict.py` |
| RF08 | Explicar cada previsão pelos fatores de maior contribuição (SHAP) | `insights/explain.py` |
| RF09 | Receber a carteira do usuário (CSV ou edição na tela) e calcular retorno, volatilidade, Sharpe, Sortino, drawdown, beta, correlação e concentração | `portfolio/metrics.py` |
| RF10 | Emitir alertas de concentração por ação e setor, correlação e drawdown | `portfolio/metrics.py` |
| RF11 | Exibir um aviso de que o sistema não é recomendação de investimento em todas as telas | `app/streamlit_app.py` |
| RF12 | (Opcional) Resumir a carteira em linguagem natural com um LLM local | `insights/llm.py` |

**Requisitos não funcionais:** reprodutível com um comando (`ibov-ranker all`) ou com "Executar tudo" no Colab; configuração centralizada em YAML; testes automatizados que rodam offline; sem dependência de chaves de API.

## 3. Resultado em uma frase

O sinal preditivo é fraco. No walk-forward, o LightGBM (AUC 0,507; Rank IC 0,013) **não supera** a regra simples de momentum (AUC 0,514; IC 0,026) e fica no nível do baseline aleatório. No holdout, os dois ficam próximos (IC de 0,053 e 0,057). O valor do sistema está mais na organização e na transparência da informação do que na previsão. Os detalhes estão em `README.md` e `reports/resultados.md`.

## 4. Análise ética

### 4.1 Vieses dos dados
- **Viés de sobrevivência.** O universo é a composição **atual** do Ibovespa. Empresas que foram excluídas, fecharam o capital ou quebraram entre 2010 e 2026 não aparecem. Por isso o simples "universo em pesos iguais" rende 21% a.a. no backtest, contra 14% do Ibovespa, um resultado inflado artificialmente. Para mitigar, comparamos sempre a estratégia com esse universo, e não só com o índice, e declaramos o viés aqui e na interface.
- **Viés de período.** O histórico cobre um ciclo brasileiro específico (Selic de 2% a 15%, recessão de 2015–16, pandemia). Padrões aprendidos nesse período podem não se repetir.
- **Desigualdade de histórico.** Empresas que abriram capital recentemente (2020–2021) só entram no modelo depois de um ano e contribuem com menos dados.
- **Qualidade da fonte.** O Yahoo Finance é uma fonte não oficial. Ajustes de proventos e renomeações de tickers podem ter erros pontuais.

### 4.2 Limitações do modelo
- O AUC fica próximo de 0,5. A probabilidade exibida (por exemplo, 57%) **não é uma certeza**, e as diferenças entre ações são pequenas.
- O modelo aprende principalmente tendência (momentum) e erra sistematicamente em anos de reversão, como 2016 e 2025.
- O backtest não considera impostos, impacto de mercado nem restrições de liquidez de cada investidor. O custo de 10 bps é uma simplificação.

### 4.3 Cuidados no uso
- **Regulação.** A Resolução CVM nº 20/2021 exige credenciamento para quem produz recomendações sobre valores mobiliários em caráter profissional. O sistema é acadêmico e de uso pessoal, e **não deve ser oferecido a terceiros como serviço de recomendação**.
- **Viés de automação.** Existe o risco de o usuário seguir o ranking cegamente. Para mitigar: a interface mostra o desempenho real do modelo contra baselines, as limitações e os fatores de cada previsão; os sinais usam linguagem descritiva ("favorável"), e não imperativa ("compre").
- **Privacidade (LGPD).** A carteira informada fica só na sessão local; nada é persistido nem enviado. O LLM opcional roda localmente (Ollama) e recebe apenas números agregados.
- **Alucinação.** Todas as explicações vêm de templates determinísticos. O LLM, quando usado, só reescreve o texto e é instruído a não inventar números.
