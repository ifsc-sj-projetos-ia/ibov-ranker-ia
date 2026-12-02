# Resultados

Gerado automaticamente por `ibov-ranker train`. Horizonte: 21 pregões. Holdout a partir de 2025-06-02 (treino final até 2025-04-30).

## Classificação — média do walk-forward (2016 → holdout)

|                     |   roc_auc |     f1 |   accuracy |   precision |   recall |   rank_ic_mean |   precision_top20 |
|:--------------------|----------:|-------:|-----------:|------------:|---------:|---------------:|------------------:|
| Maioria (aleatório) |    0.5071 | 0.5085 |     0.5072 |      0.5082 |   0.51   |         0.0138 |            0.504  |
| Regra de momentum   |    0.5137 | 0.5077 |     0.5061 |      0.5071 |   0.5095 |         0.026  |            0.511  |
| Regressão logística |    0.5039 | 0.502  |     0.5005 |      0.5015 |   0.5037 |         0.0042 |            0.5043 |
| LightGBM            |    0.5073 | 0.5063 |     0.5051 |      0.5062 |   0.5078 |         0.0134 |            0.5064 |

## Classificação — holdout (nunca usado em nenhuma escolha)

|                     |   roc_auc |     f1 |   accuracy |   precision |   recall |   rank_ic_mean |   precision_top20 |
|:--------------------|----------:|-------:|-----------:|------------:|---------:|---------------:|------------------:|
| Maioria (aleatório) |    0.5188 | 0.4839 |     0.5118 |      0.4564 |   0.5149 |         0.014  |            0.4632 |
| Regra de momentum   |    0.5226 | 0.4863 |     0.5141 |      0.4586 |   0.5175 |         0.0567 |            0.4601 |
| Regressão logística |    0.497  | 0.4742 |     0.5027 |      0.4472 |   0.5046 |         0.0064 |            0.4452 |
| LightGBM            |    0.5185 | 0.4845 |     0.5125 |      0.457  |   0.5156 |         0.053  |            0.4742 |

## Backtest — walk-forward (líquido de 10 bps por lado)

|                               |   retorno_total |   cagr |   volatilidade |   sharpe |   max_drawdown |   hit_rate_vs_ibov |
|:------------------------------|----------------:|-------:|---------------:|---------:|---------------:|-------------------:|
| Top 20% — Maioria (aleatório) |           4.914 |  0.212 |          0.253 |    0.55  |         -0.371 |              0.532 |
| Top 20% — Regra de momentum   |           7.362 |  0.258 |          0.241 |    0.728 |         -0.394 |              0.595 |
| Top 20% — Regressão logística |           5.859 |  0.231 |          0.249 |    0.628 |         -0.424 |              0.64  |
| Top 20% — LightGBM            |           7.385 |  0.258 |          0.229 |    0.752 |         -0.347 |              0.64  |
| Ibovespa                      |           2.311 |  0.138 |          0.237 |    0.303 |         -0.373 |            nan     |
| Universo (pesos iguais)       |           4.856 |  0.211 |          0.246 |    0.556 |         -0.383 |            nan     |
| CDI                           |           1.228 |  0.09  |          0.011 |  nan     |          0     |            nan     |

## Backtest — holdout (líquido de 10 bps por lado)

|                               |   retorno_total |   cagr |   volatilidade |   sharpe |   max_drawdown |   hit_rate_vs_ibov |
|:------------------------------|----------------:|-------:|---------------:|---------:|---------------:|-------------------:|
| Top 20% — Maioria (aleatório) |           0.035 |  0.024 |          0.21  |   -0.436 |         -0.139 |              0.412 |
| Top 20% — Regra de momentum   |           0.059 |  0.041 |          0.2   |   -0.386 |         -0.132 |              0.353 |
| Top 20% — Regressão logística |          -0.058 | -0.041 |          0.212 |   -0.742 |         -0.183 |              0.412 |
| Top 20% — LightGBM            |           0.135 |  0.094 |          0.209 |   -0.123 |         -0.147 |              0.353 |
| Ibovespa                      |           0.225 |  0.154 |          0.207 |    0.136 |         -0.128 |            nan     |
| Universo (pesos iguais)       |           0.018 |  0.013 |          0.218 |   -0.462 |         -0.164 |            nan     |
| CDI                           |           0.212 |  0.146 |          0.001 |  nan     |          0     |            nan     |
