# Detecção de Anomalias em Transações (Fraude em Cartão de Crédito)

Desafio DIO — pipeline completo de detecção de fraude em Python.

**Notebook:** [`deteccao-anomalias-transacoes.ipynb`](./deteccao-anomalias-transacoes.ipynb)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marceloasl99/deteccao-anomalias-transacoes/blob/main/deteccao-anomalias-transacoes.ipynb)

## Base de dados

`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
(284.807 transações · `Time`, `Amount`, `V1`–`V28` vindos de PCA, `Class` = 1 fraude / 0 normal)

## O ponto central: o desbalanceamento

| Classe | Proporção |
|--------|-----------|
| Normal (0) | ~99,83% |
| Fraude (1) | ~0,17% |

Um modelo que responde "não é fraude" para tudo acerta ~99,8% de acurácia e **não serve para nada**.
Por isso a avaliação sai da acurácia e vai para a **classe 1**:

- **Recall** — quantas fraudes reais o modelo encontrou
- **Precisão** — das marcadas como fraude, quantas eram fraude
- **F1** — equilíbrio entre as duas
- **PR AUC (average precision)** — a curva precisão × recall, mais informativa que a ROC aqui

## O que o notebook faz

1. **Explorar** — `pd.read_csv` direto da URL, primeiras linhas, `value_counts(normalize=True)`.
2. **Preparar** — `np.log1p(Amount)`, `StandardScaler`, `train_test_split` com `stratify=y`.
3. **Treinar** — baseline com Regressão Logística (`class_weight='balanced'`), Random Forest
   (`class_weight='balanced'`) e XGBoost (`scale_pos_weight`).
4. **Avaliar** — `classification_report`, ROC AUC, curvas ROC e **precisão × recall**.
5. **Ajustar** — `Pipeline` (scaler + modelo) e **limiar de decisão de 0,5 → 0,3** (tabela de
   trade-off 0,5 / 0,4 / 0,3 / 0,2), mais `GridSearchCV` escolhendo por **recall**.
6. **Explicar** — importância das variáveis (Random Forest) e **SHAP** (summary plot e
   waterfall de uma transação marcada como fraude).

## Como executar

**Google Colab (recomendado):** clique no badge acima e rode tudo (`Ambiente de execução → Executar tudo`).
A base é baixada direto do link oficial, sem precisar de arquivo local.

**Local:**

```bash
pip install pandas numpy scikit-learn matplotlib shap xgboost
jupyter notebook deteccao-anomalias-transacoes.ipynb
```

> XGBoost e SHAP são opcionais: as células têm `try/except ImportError` e só imprimem um aviso
> se a biblioteca não estiver instalada.

## Ideias para evoluir (do enunciado)

- Comparar **undersampling** e **oversampling (SMOTE)** pelo recall.
- Levar o **Random Forest** para o Pipeline com ajuste de limiar.
- Ampliar a busca de hiperparâmetros do `GridSearchCV`.
- Criar variáveis de **comportamento ao longo do tempo** (transações em sequência).
- Testar outros classificadores e comparar todos pelo **recall**, nunca pela acurácia.
