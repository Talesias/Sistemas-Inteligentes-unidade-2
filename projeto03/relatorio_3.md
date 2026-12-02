# Relatório 3 — CNN para classificação de imagens de satélite (EuroSAT)

**Autor:** Tales Igor — UFERSA, Campus Pau dos Ferros
**Disciplina:** Sistemas Inteligentes
**Notebook:** [projeto03.ipynb](projeto03.ipynb)

## Objetivo
Classificar imagens RGB 64×64 do EuroSAT em 10 classes de cobertura do solo e avaliar o efeito de *data augmentation*.

## Dados e preparação
- 27.000 imagens em 10 classes, divididas de forma estratificada (semente 42): **70% treino (18.900), 15% validação (4.050), 15% teste (4.050)**.
- Normalização Z-score por canal, com média e desvio calculados só no treino.
- Média (R, G, B): 0,344 / 0,380 / 0,408. Desvio: 0,202 / 0,137 / 0,115.

## Arquitetura
- 3 blocos `Conv(3×3) → ReLU → MaxPool(2)` com 32, 64 e 128 filtros.
- Classificador: `Flatten → Linear(8192, 128) → ReLU → Linear(128, 10)`.
- **1.143.242 parâmetros treináveis.**
- `CrossEntropyLoss`, Adam (lr = 1e-3), lote de 64, 30 épocas; o checkpoint guardado é o de menor loss de validação.

## Modelo base (sem augmentation)

Resultados no teste:

| Acurácia | Precisão macro | Recall macro | F1 macro |
|---|---|---|---|
| 0,8973 | 0,8949 | 0,8954 | 0,8942 |

Pares de classes mais confundidos:

| Par | Erros (A→B / B→A) | Total |
|---|---|---|
| HerbaceousVegetation ↔ PermanentCrop | 53 / 15 | 68 |
| Highway ↔ River | 23 / 26 | 49 |
| AnnualCrop ↔ River | 15 / 10 | 25 |

Os pares são visualmente plausíveis: vegetação herbácea e cultura permanente têm textura parecida, e estradas e rios formam faixas lineares.

**Sinal de overfitting:** no log recuperado, a acurácia de treino chega a 98,9% na época 30, mas a de validação fica em ~89,8%. A loss de validação sobe de 0,35 (época 5) para 0,62 (época 30), enquanto a de treino cai para 0,03.

## Com data augmentation
- Transformações só no treino: flip horizontal, flip vertical e rotação aleatória de até 180°.
- Em imagens de satélite (visão de cima) não existe "lado certo", então essas transformações preservam o rótulo.
- Validação e teste **não** recebem augmentation, para a avaliação ser estável, reprodutível e representar os dados reais.

| Época | Treino Loss / Acc | Val Loss / Acc |
|---|---|---|
| 1 | 1,0215 / 0,6216 | 0,7980 / 0,7128 |
| 10 | 0,3085 / 0,8929 | 0,2983 / 0,8904 |
| 20 | 0,1920 / 0,9337 | 0,2414 / 0,9205 |
| 30 | 0,1587 / 0,9433 | 0,2183 / 0,9264 |

- Menor loss de validação na **época 26**: 0,1942, com acurácia de validação de **93,48%**.
- As curvas de treino e validação ficam muito mais próximas do que no modelo base, o que indica menos overfitting.
- Treino concluído em ~1.658 s.

## Comparação
Na validação, a versão com augmentation supera a base em acurácia (93,5% contra ~89,8%) e em loss (0,19 contra 0,62). A base também tem acurácia de treino bem maior que a de validação, o que o augmentation corrige.

## Limitações
- A execução do modelo base foi interrompida e os resultados originais do treino foram perdidos, restando só o log parcial recuperado (épocas 1, 5, 10, 15, 20, 25 e 30). Não há curva completa nem época do melhor checkpoint para ele.
- A avaliação no teste do modelo com augmentation e a comparação final no teste não foram executadas, então a comparação acima é feita com a validação.

## Como executar
```bash
pip install numpy pandas matplotlib scikit-learn torch torchvision seaborn jupyter
jupyter notebook projeto03.ipynb
```
O EuroSAT é baixado automaticamente via `torchvision` (pasta `./data`).
