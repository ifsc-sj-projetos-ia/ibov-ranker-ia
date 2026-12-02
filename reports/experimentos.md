# Experimentos de ablação (walk-forward 2016–2025)

Métricas médias nos folds anuais. Gerado por `ibov-ranker experiments`.

| variante                                 |   roc_auc |   rank_ic | folds_ic_positivo   |   precision_top20 |
|:-----------------------------------------|----------:|----------:|:--------------------|------------------:|
| todas as features, pouco regularizado    |    0.4967 |    0.0034 | 6/10                |            0.5146 |
| só ações, pouco regularizado             |    0.5014 |   -0.0049 | 5/10                |            0.495  |
| todas as features, regularizado          |    0.5003 |    0.0111 | 6/10                |            0.5096 |
| só ações, regularizado                   |    0.5037 |    0.0054 | 5/10                |            0.5068 |
| só ações, muito regularizado (escolhido) |    0.5073 |    0.0134 | 6/10                |            0.5064 |
