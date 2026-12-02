# Relatório 1 — Adaline para classificação de retornos de radar (Ionosphere)

**Autor:** Tales Igor — UFERSA, Campus Pau dos Ferros
**Disciplina:** Sistemas Inteligentes
**Notebook:** [projeto01.ipynb](projeto01.ipynb)

## Objetivo
Classificar retornos de radar da ionosfera como **bons** (`g`, +1) ou **ruins** (`b`, −1) com uma Adaline implementada do zero em NumPy.

## Dados e preparação
- Dataset Ionosphere (UCI): 351 amostras e 34 atributos, sem valores ausentes; 225 `g` e 126 `b`.
- O atributo constante `attr_02` foi removido, ficando 33 atributos.
- Divisão estratificada 80/20 (`random_state=42`): 280 amostras de treino e 71 de teste.
- Padronização Z-score ajustada **só no treino**, para evitar vazamento de dados.

## Modelo
- Adaline com atualização amostra a amostra (regra Delta), pesos iniciais pequenos e ordem das amostras sorteada a cada época.
- 200 épocas, comparando cinco taxas de aprendizagem. O notebook justifica a escolha de η pela condição de estabilidade `0 < η < 2/λmax`.

## Escolha de η

| η | EQM final (treino) |
|---|---|
| 1e-4 | 0,3815 |
| **1e-3** | **0,3702** |
| 1e-2 | 0,4180 |
| 5e-2 | divergiu |
| 1e-1 | divergiu |

Foi escolhido **η = 1e-3**, o de menor EQM estável.

## Resultados no teste (classe positiva = `g`)

| | Previsto Bom | Previsto Ruim |
|---|---|---|
| **Real Bom** | 46 | 0 |
| **Real Ruim** | 6 | 19 |

| Acurácia | Precisão | Revocação | F1 |
|---|---|---|---|
| 0,9155 | 0,8846 | 1,0000 | 0,9388 |

## Análise
- O modelo não deixou passar nenhum retorno bom (zero falsos negativos). Os 6 erros são falsos positivos: retornos ruins aceitos como bons.
- A revocação da classe ruim é 19/25 = 0,76. Com classes desbalanceadas (64% `g`), a acurácia sozinha esconde isso, por isso a matriz de confusão e o F1 importam.
- Falso positivo é pior quando decisões automáticas dependem de leituras limpas. Falso negativo é pior quando o objetivo é não perder nenhum eco útil.

## Limitações
- O teste tem só 71 amostras, então as métricas variam bastante com a divisão.
- No `classification_report` do notebook os nomes das classes aparecem invertidos (o sklearn ordena os rótulos como −1, +1 e o `target_names` foi passado na ordem oposta). Os números da matriz de confusão e das métricas acima estão corretos.

## Como executar
```bash
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook projeto01.ipynb
```
O dataset é baixado automaticamente da UCI.
