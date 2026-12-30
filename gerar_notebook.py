import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


cells = [
    md("""# Detecção de Anomalias em Transações — Desafio DIO

Pipeline completo de detecção de fraude em cartão de crédito.

- **Base:** https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
- **Aprendizado principal:** com 0,17% de fraudes, a **acurácia engana**. As métricas que importam
  são **recall**, **precisão** e **F1 da classe 1 (fraude)**.
- **Fluxo:** explorar -> preparar -> treinar (baseline e modelos) -> avaliar -> ajustar (pipeline + limiar) -> explicar (importância + SHAP).
"""),
    md("## 1. Importações"),
    code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve,
                             precision_recall_curve, average_precision_score)

pd.set_option("display.max_columns", 40)
RANDOM_STATE = 42"""),
    md("## 2. Exploração dos dados"),
    code("""URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(URL)
print("Linhas:", df.shape[0], "| Colunas:", df.shape[1])
df.head()"""),
    code("""# A classe é extremamente desbalanceada
print(df["Class"].value_counts())
print()
print("Proporcao:")
print(df["Class"].value_counts(normalize=True).round(5))"""),
    code("""print("Nulos por coluna:", int(df.isna().sum().sum()))
df[["Time", "Amount"]].describe()"""),
    md("""### Por que acurácia engana

Um modelo que diga "não é fraude" em 100% dos casos acerta ~99,83% e **não encontra nenhuma fraude**.
Por isso avaliamos a **classe 1**: recall (quantas fraudes pegamos), precisão (quantas marcações
eram fraude de fato) e F1 (o equilíbrio das duas)."""),
    md("## 3. Preparação"),
    code("""# log1p reduz a assimetria do valor (Amount vai de 0 a ~25.000)
df["LogAmount"] = np.log1p(df["Amount"])

X = df.drop(columns=["Class", "Amount"])
y = df["Class"].astype(int)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)
print("Treino:", X_train.shape, "| Teste:", X_test.shape)
print("Fraudes no treino:", int(y_train.sum()), "| no teste:", int(y_test.sum()))"""),
    md("## 4. Modelos"),
    code("""def avaliar(nome, modelo, X_test, y_test):
    proba = modelo.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print("===== " + nome + " =====")
    print(classification_report(y_test, pred, digits=4))
    print("ROC AUC:", round(roc_auc_score(y_test, proba), 4))
    print("PR AUC (average precision):", round(average_precision_score(y_test, proba), 4))
    return proba"""),
    code("""# 4.1 Baseline: regressão logística com peso balanceado
lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
lr.fit(X_train, y_train)
proba_lr = avaliar("Regressao Logistica (baseline)", lr, X_test, y_test)"""),
    code("""# 4.2 Random Forest com peso balanceado
rf = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
)
rf.fit(X_train, y_train)
proba_rf = avaliar("Random Forest", rf, X_test, y_test)"""),
    code("""# 4.3 XGBoost (opcional: roda se estiver instalado no ambiente)
try:
    from xgboost import XGBClassifier
    razao = (y_train == 0).sum() / max(1, (y_train == 1).sum())
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.1,
        scale_pos_weight=razao, eval_metric="aucpr",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    proba_xgb = avaliar("XGBoost", xgb, X_test, y_test)
except ImportError:
    print("xgboost nao instalado - pule esta celula (pip install xgboost).")
    proba_xgb = None"""),
    md("## 5. Curvas ROC e Precisão x Recall"),
    code("""fig, ax = plt.subplots(1, 2, figsize=(13, 5))

modelos = [("Logistica", proba_lr), ("Random Forest", proba_rf)]
if proba_xgb is not None:
    modelos.append(("XGBoost", proba_xgb))

for nome, proba in modelos:
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax[0].plot(fpr, tpr, label=nome + " (AUC=" + str(round(roc_auc_score(y_test, proba), 3)) + ")")
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ax[1].plot(rec, prec, label=nome + " (AP=" + str(round(average_precision_score(y_test, proba), 3)) + ")")

ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set(xlabel="Falsos positivos", ylabel="Verdadeiros positivos", title="Curva ROC")
ax[1].set(xlabel="Recall", ylabel="Precisao", title="Curva Precisao x Recall (a mais util aqui)")
for a in ax:
    a.legend()
    a.grid(alpha=0.3)
plt.tight_layout()
plt.show()"""),
    md("""## 6. Pipeline + ajuste de limiar

Baixar o limiar de 0,5 para **0,3** aumenta o recall: o modelo marca mais transações como
suspeitas e, com isso, deixa menos fraude passar (ao custo de mais alarmes falsos — o
trade-off que o banco decide)."""),
    code("""pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
])
pipeline.fit(X_train, y_train)

proba_pipe = pipeline.predict_proba(X_test)[:, 1]
for limiar in (0.5, 0.4, 0.3, 0.2):
    pred = (proba_pipe >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    recall = tp / (tp + fn)
    precisao = tp / (tp + fp) if (tp + fp) else 0.0
    print("limiar", limiar, "-> recall:", round(recall, 3),
          "precisao:", round(precisao, 3), "TP:", tp, "FN:", fn, "FP:", fp)"""),
    md("## 7. Busca de hiperparâmetros (escolhendo por recall)"),
    code("""param_grid = {
    "clf__C": [0.01, 0.1, 1],
    "clf__class_weight": ["balanced", None],
}
busca = GridSearchCV(
    pipeline, param_grid, scoring="recall", refit=True, cv=3, n_jobs=-1, verbose=1
)
busca.fit(X_train, y_train)
print("Melhores parametros:", busca.best_params_)
print("Recall (treino, refit):", round(busca.best_score_, 4))

melhor = busca.best_estimator_
avaliar("Melhor pipeline (limiar 0.5)", melhor, X_test, y_test)"""),
    md("## 8. Explicabilidade — o que pesou na decisão"),
    code("""importancias = pd.Series(rf.feature_importances_,
                        index=df.drop(columns=["Class", "Amount"]).columns)
importancias.sort_values(ascending=False).head(12).plot(kind="barh", figsize=(8, 5))
plt.gca().invert_yaxis()
plt.title("Top 12 variaveis mais importantes - Random Forest")
plt.xlabel("Importancia")
plt.tight_layout()
plt.show()"""),
    code("""# SHAP (opcional)
try:
    import shap
    amostra = X_test[:300]
    explainer = shap.Explainer(rf.predict_proba, amostra)
    valores = explainer(amostra)
    shap.summary_plot(valores[:, :, 1], amostra,
                      feature_names=df.drop(columns=["Class", "Amount"]).columns)
    idx = int(np.argmax(proba_rf[:300]))
    shap.plots.waterfall(valores[idx, :, 1], max_display=10)
except ImportError:
    print("shap nao instalado - pip install shap")"""),
    md("""## 9. Conclusões

- **Acurácia não serve** para base desbalanceada: medimos pelo **recall, precisão, F1 e PR AUC**.
- `class_weight="balanced"` e `scale_pos_weight` (XGBoost) compensam a raridade da fraude.
- A **curva precisão x recall** é a mais informativa; o limiar de decisão é um botão de
  negócio: baixar pega mais fraude, custa mais alarme falso.
- Variáveis **V** (PCA) e o **LogAmount** aparecem como relevantes; SHAP mostra o peso
  de cada uma em uma decisão individual.
- Próximos passos: undersampling x oversampling (SMOTE), novos atributos de comportamento no
  tempo, e modelos adicionais comparados sempre pelo recall.
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
Path("deteccao-anomalias-transacoes.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8"
)
print("notebook escrito:", len(cells), "celulas")
