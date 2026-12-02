# ibov-ranker-ia

**Ranking de ações da B3 pela probabilidade de superar o Ibovespa nos próximos 21 pregões, com insights de carteira.**

Projeto prático de IA — ICD / ADS · IFSC São José · Licença MIT<br>
Autor: Nicolas Franzósi Dos Santos

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ifsc-sj-projetos-ia/ibov-ranker-ia/blob/main/notebooks/01_pipeline_colab.ipynb)

🌐 **[App online: ibov-ranker-ia.streamlit.app](https://ibov-ranker-ia.streamlit.app/)** · 📊 [Slides da apresentação (PDF)](reports/apresentacao.pdf) · 📄 [Relatório curto](reports/relatorio.md) · 📈 [Resultados completos](reports/resultados.md)

> ⚠️ **Ferramenta educacional.** As saídas são estimativas estatísticas baseadas em dados históricos e **não constituem recomendação de investimento** (ver [Análise ética](#análise-ética-e-limitações)).

---

## Problema e motivação

O investidor pessoa física costuma decidir com base em notícias, dicas ou "achismo", e tem dificuldade de responder duas perguntas:

1. **Entre as ações do Ibovespa, quais têm sinais estatísticos mais favoráveis no curto prazo?**
2. **Minha carteira está concentrada, arriscada ou correlacionada demais?**

O sistema responde às duas perguntas:

- **Ranking:** um modelo de *machine learning* estima, para cada ação, a probabilidade de ela **render mais que o Ibovespa nos próximos 21 pregões** (cerca de 1 mês). As ações recebem um sinal: *Favorável* (top 20%), *Neutro* ou *Desfavorável* (bottom 20%).
- **Explicação:** cada previsão vem acompanhada dos fatores que mais pesaram a favor e contra, calculados com SHAP.
- **Carteira:** o usuário informa suas posições e recebe métricas de risco e retorno (Sharpe, Sortino, drawdown, beta, correlação, concentração por ação e por setor), alertas e o sinal do modelo para cada ação.

O impacto prático é trocar a decisão por intuição por métricas transparentes. A avaliação também é honesta: o sistema mostra **o quanto o modelo realmente funciona**, o que inclui mostrar quando ele não supera uma regra simples.

## Dados

| Fonte | O quê | Acesso |
|---|---|---|
| Yahoo Finance (`yfinance`) | OHLCV diário **ajustado** por proventos e desdobramentos de 88 ações do Ibovespa, mais o índice (`^BVSP`), desde 2010 | Gratuito, sem token |
| Banco Central — SGS | CDI diário (série 12) e meta Selic (série 432) | API pública, sem token |

O universo está em `configs/universe_ibov.csv`, com a composição **atual** do Ibovespa e o setor de cada ação. Tickers renomeados em 2025, como AXIA3, EMBJ3 e MBRF3, já vêm com o histórico completo no Yahoo.

**Tratamento** (`src/ibov_ranker/features/dataset.py`):

- Alinhamento de todas as ações no calendário de pregões do Ibovespa. Dias sem negociação são preenchidos com o último preço, por no máximo 5 pregões.
- Filtros de **elegibilidade** em cada data: preço ≥ R$ 1, volume financeiro médio de 21 dias ≥ R$ 5 mi e ≥ 252 pregões de histórico.
- **15 features técnicas** por ação: retornos de 1, 3 e 6 meses; momentum 12-1; retorno relativo ao Ibovespa; volatilidade de 20 e 60 dias; RSI(14); distância das médias de 50 e 200 dias; queda desde a máxima de 1 ano; beta de 60 dias; liquidez; e volume recente contra a média.
- Cada feature é convertida em **percentil cross-sectional**, ou seja, a posição da ação entre as elegíveis do mesmo dia. Isso deixa as features estacionárias e comparáveis entre 2010 e 2026.
- **Alvo:** `y = 1` se `retorno(ação, t → t+21) > retorno(Ibovespa, t → t+21)`. A taxa de positivos é de 49,9%, então as classes estão balanceadas.

O painel final tem **255 mil observações** (ação × dia), 87 ações e 3.941 pregões. O teste `tests/test_no_lookahead.py` garante que nenhuma feature usa informação futura: o teste altera todos os preços posteriores a uma data e verifica que as features até essa data não mudam.

![EDA](reports/figures/eda.png)

## Modelo e resultados

### Protocolo de avaliação

- **Validação walk-forward:** um fold por ano, de 2016 a maio de 2025. O treino usa uma janela expansiva com **embargo de 21 pregões**, porque os alvos de dias vizinhos se sobrepõem e, sem embargo, haveria vazamento. Não se usa *split* aleatório.
- **Holdout:** de jun/2025 a nov/2026. Esse período **nunca** participou de nenhuma escolha: nem de features, nem de hiperparâmetros, nem de modelo.
- **Regra de decisão:** em cada data, a metade de cima do score é classificada como 1. A regra usa o ranking porque o objetivo é ordenar as ações.
- **Métricas de ML:** ROC-AUC, F1, acurácia, precisão e *recall*, mais **Rank IC** (correlação de Spearman entre o score e o retorno futuro em cada data) e precisão no top 20%.
- **Métricas financeiras:** backtest comprando o top 20% em pesos iguais a cada 21 pregões, com **custo de 10 bps por lado**. A estratégia é comparada com o Ibovespa, com o universo em pesos iguais e com o CDI.

### Modelos comparados

| Modelo | Papel |
|---|---|
| Maioria (score aleatório) | Mede o "piso de ruído" |
| Regra de momentum 12-1 | Baseline de mercado clássico, sem treino |
| Regressão logística | Baseline linear |
| **LightGBM** | Modelo principal, com hiperparâmetros escolhidos por busca em grade no walk-forward |

**Ablação** (`reports/experimentos.md`): incluir features de mercado e macro (Selic, regime do Ibovespa) **piorou** o modelo, porque ele passou a "decorar" regimes. Mais regularização (árvores rasas, ≥ 2.000 amostras por folha) melhorou o resultado de forma consistente. A configuração final usa só features por ação, com `num_leaves=3`, `min_child_samples=2000` e `n_estimators=300`.

### Resultados

| | ROC-AUC | F1 | Acurácia | Rank IC | Precisão top 20% |
|---|---|---|---|---|---|
| **Walk-forward (média 2016–2025)** | | | | | |
| Maioria (aleatório) | 0,507 | 0,509 | 0,507 | 0,014 | 0,504 |
| Regra de momentum | **0,514** | 0,508 | 0,506 | **0,026** | **0,511** |
| Regressão logística | 0,504 | 0,502 | 0,501 | 0,004 | 0,504 |
| LightGBM | 0,507 | 0,506 | 0,505 | 0,013 | 0,506 |
| **Holdout (jun/2025 → nov/2026)** | | | | | |
| Maioria (aleatório) | 0,519 | 0,484 | 0,512 | 0,014 | 0,463 |
| Regra de momentum | **0,523** | **0,486** | **0,514** | **0,057** | 0,460 |
| Regressão logística | 0,497 | 0,474 | 0,503 | 0,006 | 0,445 |
| LightGBM | 0,519 | 0,485 | 0,513 | 0,053 | **0,474** |

Tabelas completas, inclusive o backtest, ficam em [`reports/resultados.md`](reports/resultados.md), que é gerado automaticamente.

![Backtest walk-forward](reports/figures/backtest_cv.png)
![Métricas por ano](reports/figures/cv_por_ano.png)

### Análise crítica

1. **O sinal é fraco, e isso é esperado.** Com dados só de preço, num mercado líquido, um AUC perto de 0,51 está dentro da literatura. Um AUC de 0,70 indicaria vazamento de dados, não sucesso.
2. **O LightGBM não superou a regra de momentum no walk-forward.** O Rank IC dele (0,013) é igual ao do baseline aleatório (0,014), que serve de "piso de ruído". O modelo aprendeu essencialmente momentum: é a feature mais importante, com 28% do ganho. No holdout, os dois ficam próximos (IC de 0,053 contra 0,057), e o LightGBM tem a melhor precisão no top 20%.
3. **O modelo falha em anos de reversão.** Em 2016 e 2025, anos de forte recuperação da bolsa em que ações que vinham mal se recuperaram, o IC de todos os modelos baseados em tendência ficou negativo (veja o gráfico por ano).
4. **O backtest engana se lido sozinho.** No walk-forward, o top 20% do LightGBM rendeu 25,8% a.a. contra 13,8% do Ibovespa. Mas o **universo em pesos iguais**, sem modelo nenhum, já rendeu 21,1% a.a. Grande parte do ganho vem de dois efeitos: o equal-weight e o **viés de sobrevivência** (o universo atual exclui empresas que saíram do índice). O ganho que dá para atribuir ao ranking é a diferença em relação ao universo, de cerca de 5 p.p. a.a.
5. **No holdout, o ranking agregou valor relativo, mas perdeu do índice.** O top 20% do LightGBM rendeu +13,5% contra +1,8% do universo em pesos iguais. Já o Ibovespa, puxado por poucas empresas grandes, rendeu +22,5%. Só 44% das ações superaram o índice no período.

**Conclusão:** como ferramenta, o sistema é útil para **organizar a informação** (ranking, fatores, risco da carteira). Como "previsor", o valor dele está no limite do ruído, e a interface diz isso explicitamente.

## Instruções de execução

### Google Colab (recomendado para avaliação)

Abra [`notebooks/01_pipeline_colab.ipynb`](notebooks/01_pipeline_colab.ipynb) pelo badge acima e use *Ambiente de execução → Executar tudo*. O notebook leva cerca de 3 minutos e reproduz todos os números deste README.

### Local

**Windows (PowerShell):**

```powershell
git clone https://github.com/ifsc-sj-projetos-ia/ibov-ranker-ia.git
cd ibov-ranker-ia
python -m venv .venv
.venv\Scripts\Activate.ps1          # se der erro de permissão: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -e ".[dev]"

ibov-ranker all                      # baixa dados → features → treino/validação → ranking → figuras
ibov-ranker experiments              # (opcional) tabela de ablação
python -m pytest                     # 17 testes, offline, ~2 s

python -m streamlit run app/streamlit_app.py
```

**Linux / macOS:**

```bash
git clone https://github.com/ifsc-sj-projetos-ia/ibov-ranker-ia.git
cd ibov-ranker-ia
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

ibov-ranker all
ibov-ranker experiments              # opcional
python -m pytest

python -m streamlit run app/streamlit_app.py
```

Use sempre `python -m streamlit` e `python -m pip` com o ambiente ativado. Assim o app roda com o mesmo Python em que o projeto foi instalado, e não com uma instalação global (que pode ter um Streamlit antigo ou não ter as dependências).

> **Reprodutibilidade exata:** o Yahoo reajusta preços históricos a cada novo provento, então um download feito em outro dia pode mudar as métricas a partir da 4ª casa decimal. Os números deste README foram gerados com dados até **01/12/2026**. Para reproduzi-los exatamente, defina `end: "2026-12-02"` em `configs/config.yaml`.

Comandos individuais: `ibov-ranker ingest | build | train [--tune] | predict | report | snapshot` (o último atualiza os dados que o app online usa). Use `--refresh` para baixar dados novos. Toda a configuração (horizonte, filtros, datas, hiperparâmetros, custos) está em `configs/config.yaml`.

### Interface (Streamlit)

O app está publicado em **[ibov-ranker-ia.streamlit.app](https://ibov-ranker-ia.streamlit.app/)**. Por causa das regras da organização, o deploy é feito a partir de um fork pessoal deste repositório. Na nuvem, o app lê os dados enxutos versionados em `snapshot/`, sem rodar o pipeline. Localmente, rode `python -m streamlit run app/streamlit_app.py`.

- **🏆 Ranking:** todas as ações com probabilidade e sinal, com filtro por setor.
- **🔎 Ação:** explicação em texto, gráfico SHAP dos fatores e preço contra o Ibovespa.
- **💼 Carteira:** permite subir um CSV (`ticker,quantidade,preco_medio`; exemplo em `examples/carteira_exemplo.csv`) ou editar a tabela direto na tela. Mostra métricas de risco, alertas, exposição setorial, matriz de correlação e o sinal do modelo para cada posição.
- **🧪 Modelo:** métricas, backtests e limitações.
- **Opcional:** se o [Ollama](https://ollama.com) estiver rodando localmente, aparece um botão para reescrever o resumo da carteira com um LLM. O LLM recebe só os números já calculados e não decide nada.

## Estrutura

```
configs/            config.yaml + universo (ticker, setor)
src/ibov_ranker/
  ingest/           yfinance (preços) e BCB (CDI/Selic), com cache em Parquet
  features/         features técnicas, ranking cross-sectional, alvo
  models/           walk-forward + embargo, modelos, métricas, backtest, tuning, ablação
  portfolio/        métricas e alertas de carteira
  insights/         explicações por template (SHAP) + LLM opcional
  reporting.py      figuras e reports/resultados.md
  cli.py            comando `ibov-ranker`
app/                Streamlit
notebooks/          notebook reprodutível (Colab)
reports/            métricas, figuras, relatório curto
snapshot/           dados enxutos para o app rodar no deploy
tests/              testes com dados sintéticos (inclui teste de look-ahead)
```

## Análise ética e limitações

O resumo está abaixo. A versão completa fica em [`reports/relatorio.md`](reports/relatorio.md).

- **Regulação:** pela Resolução CVM nº 20/2021, produzir e distribuir recomendações sobre valores mobiliários **em caráter profissional** exige credenciamento de analista. Este projeto é acadêmico e de uso pessoal, e a interface exibe esse aviso o tempo todo.
- **Vieses dos dados:** viés de sobrevivência (universo atual), período de amostra específico (juros altos e baixos no Brasil) e ações com pouco histórico (IPOs de 2020–2021).
- **Viés de automação:** probabilidades de "57%" podem parecer mais certas do que são. Por isso a interface mostra as métricas reais e o desempenho contra o aleatório.
- **Privacidade (LGPD):** os dados da carteira ficam apenas na sessão local do usuário e não são enviados a servidores. O LLM opcional roda localmente.

## Próximos passos

- Composição **histórica** do Ibovespa, para eliminar o viés de sobrevivência.
- Features fundamentalistas *point-in-time* (CVM Dados Abertos).
- Modelos de *ranking* (LambdaRank) e alvo ajustado ao risco.
- Outras bolsas: o pipeline independe de mercado; basta trocar o universo e o benchmark no `config.yaml`.

## Licença

[MIT](LICENSE)
