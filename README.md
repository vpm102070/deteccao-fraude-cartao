# Detecção de Fraudes em Cartões de Crédito com Machine Learning

Projeto de classificação binária desenvolvido como desafio prático da **DIO**, focado na identificação de transações fraudulentas em um cenário de **desbalanceamento extremo de classes** (~0,17% de fraudes), combinando modelagem preditiva, ajuste de limiar de decisão orientado a negócio e explicabilidade com **SHAP**.

---

## 1. Contexto e Problema de Negócio

Em operações financeiras e meios de pagamento, modelos antifraude precisam equilibrar dois custos opostos:

* **Falso Negativo (Fraude não detectada):** gera perda financeira direta com *chargebacks*, custos operacionais de contestação e exposição regulatória.
* **Falso Positivo (Transação legítima bloqueada):** provoca atrito com o cliente, perda de receita de intercâmbio (*MDR*) e aumento no custo de atendimento/verificação.

Como a base possui **99,83% de transações legítimas**, a **Acurácia** torna-se uma métrica enganosa. Por isso, a avaliação dos modelos foi guiada por **PR-AUC** (*Precision-Recall AUC*), **Recall**, **Precisão** e **F1-Score**.

---

## 2. Dataset e Estrutura do Pipeline

* **Origem dos dados:** *Credit Card Fraud Detection* (transações europeias de cartão de crédito, carregadas diretamente via URL oficial no notebook, sem necessidade de subir o arquivo `.csv` ao repositório).
* **Particionamento:** Divisão estratificada em treino e teste (80% / 20%), resultando em **56.962 transações** e **98 fraudes** no conjunto de teste.
* **Pré-processamento:** Padronização (`StandardScaler`) das variáveis `Time` e `Amount` (as demais variáveis `V1` a `V28` já são componentes principais resultantes de PCA).

### Etapas Executadas no Notebook (`.ipynb`)
1. **Análise Exploratória (EDA):** diagnóstico do desbalanceamento e distribuição dos valores transacionados.
2. **Baseline e Modelos com Ponderação de Classes:** treinamento de *Logistic Regression*, *Random Forest* (`class_weight='balanced'`) e *XGBoost* (`scale_pos_weight`).
3. **Avaliação Visual:** curvas **ROC** e **Precision-Recall (PR)** comparativas e **Matrizes de Confusão**.
4. **Otimização e Calibração de Limiar:** busca de hiperparâmetros via `RandomizedSearchCV` e análise de sensibilidade do *threshold* de classificação (`0,50` vs. `0,30`).
5. **Rebalanceamento de Dados:** comparação entre *Random Undersampling* e *SMOTE*.
6. **Explicabilidade (XAI):** interpretação global e local das predições utilizando valores **SHAP**.

---

## 3. Resultados Experimentais

### 3.1. Comparação dos Modelos (Conjunto de Teste: 56.962 transações | 98 fraudes
