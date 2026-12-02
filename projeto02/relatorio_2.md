# Relatório 2 — MLP para detecção de intrusão em redes (NSL-KDD)

**Autor:** Tales Igor — UFERSA, Campus Pau dos Ferros
**Disciplina:** Sistemas Inteligentes
**Notebook:** [projeto02.ipynb](projeto02.ipynb)

## Objetivo
Classificar conexões de rede como **normal (0)** ou **ataque (1)**, treinando no `KDDTrain+` e avaliando no `KDDTest+`.

## Dados e preparação
- Treino completo: 125.973 conexões (46,54% ataques). Teste: 22.544 conexões (56,92% ataques).
- Rótulo binarizado: `normal → 0`, qualquer ataque → `1`. A coluna `difficulty_level` foi descartada.
- One-hot nas colunas `protocol_type`, `service` e `flag`, com colunas do teste alinhadas às do treino, totalizando **122 atributos**.
- Z-score nos atributos numéricos usando média e desvio do treino.
- Validação: últimos 20% do treino, **sem embaralhar** (100.778 treino / 25.195 validação).

## Modelo e treinamento
- Saída com 1 logit e `BCEWithLogitsLoss`; otimizador Adam (lr = 1e-3), lote de 256, 50 épocas, semente fixa.
- Três topologias comparadas pela menor loss de validação:

| Topologia | Melhor Val Loss | Época |
|---|---|---|
| MLP (64) | 0,0108 | 46 |
| MLP (128, 64) + ReLU + dropout 0,1 | 0,0097 | 33 |
| **MLP (256, 128, 64) + GELU + dropout 0,2** | **0,0087** | 38 |

A topologia vencedora é restaurada no melhor ponto de validação antes do teste.

## Resultados no KDDTest+ (limiar 0,5)

| Acurácia | Precisão | Recall | F1 |
|---|---|---|---|
| 0,7974 | 0,9679 | 0,6663 | 0,7892 |

## Análise
- **Precisão alta, recall baixo:** quando o modelo acusa ataque, quase sempre acerta, mas cerca de 1 em cada 3 ataques passa como tráfego normal.
- Em um IDS, falso negativo costuma ser mais grave, pois o ataque não é detectado. Falso positivo gera alertas indevidos e cansaço da equipe de segurança.
- Baixar o limiar (por exemplo, para 0,3) aumentaria o recall à custa de mais falsos positivos. Subir o limiar faz o inverso. Esse ajuste não foi aplicado no notebook; está discutido, não testado.
- A loss de validação é muito baixa (~0,009), mas o desempenho no teste é bem menor. A validação sai do mesmo arquivo de treino, enquanto o `KDDTest+` tem proporção de ataques diferente (56,9% contra 46,5%), então a validação superestima o desempenho real.

## Limitações
- O limiar de decisão ficou fixo em 0,5.
- A divisão de validação foi sequencial, sem embaralhar.

## Como executar
```bash
pip install numpy pandas matplotlib scikit-learn torch jupyter
jupyter notebook projeto02.ipynb
```
Requer `KDDTrain+.txt` e `KDDTest+.txt` (NSL-KDD). Ajuste `TRAIN_PATH` e `TEST_PATH` no notebook.
