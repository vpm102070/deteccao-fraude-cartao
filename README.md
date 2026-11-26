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

### 3.1. Comparação dos Modelos (Conjunto de Teste: 56.962 transações | 98 fraudes)

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Balanced)** | 0,7449 | 0,8488 | 0,7935 | 0,9660 | **0,8425** |
| **XGBoost (Weighted)** | **0,8776** | 0,3525 | 0,5029 | **0,9736** | 0,8084 |
| **Logistic Regression (Baseline)** | 0,6531 | 0,8205 | 0,7273 | 0,9606 | 0,7363 |

### 3.2. Ajuste de Hiperparâmetros e Limiar de Decisão (Random Forest Otimizado)

Melhores hiperparâmetros encontrados via `RandomizedSearchCV`:
* `n_estimators = 120`
* `max_depth = 12`
* `min_samples_leaf = 3`

| Limiar de Decisão | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) |
| :--- | :---: | :---: | :---: |
| **0,50 (Padrão)** | 0,7551 | **0,8506** | 0,8000 |
| **0,30 (Ajustado)** | **0,8367** | 0,7961 | **0,8159** |

### 3.3. Comparação das Técnicas de Rebalanceamento (Random Forest)

| Técnica | Amostras no Treino | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Undersampling** | 788 | **0,9082** | 0,0430 | 0,0821 | 0,6753 |
| **SMOTE (Oversampling)** | 454.902 | 0,8776 | **0,4279** | **0,5753** | **0,8058** |

---

## 4. Principais Conclusões e Decisão Técnica

* **Superioridade do Random Forest Otimizado com Limiar `0,30`:** ao reduzir o ponto de corte de `0,50` para `0,30`, a captura de fraudes (**Recall**) subiu de **75,51% para 83,67%** (identificando 82 das 98 fraudes no teste), mantendo a **Precisão em 79,61%** e atingindo o maior **F1-Score (0,8159)** de todo o estudo.
* **Inviabilidade Operacional do Undersampling Puro:** embora o *Random Undersampling* tenha alcançado 90,82% de Recall, a perda drástica de informação reduziu a Precisão para **4,30%**, o que geraria um volume excessivo de bloqueios indevidos em produção.
* **Governança com SHAP:** a análise SHAP permitiu identificar quais componentes principais (`V1`–`V28`) e faixas de valor mais influenciam cada alerta de fraude, trazendo auditabilidade e suporte à tomada de decisão para equipes de prevenção a perdas.

---

## 5. Tecnologias Utilizadas

* **Linguagem:** Python 3
* **Manipulação e Análise de Dados:** `pandas`, `numpy`
* **Machine Learning e Rebalanceamento:** `scikit-learn`, `xgboost`, `imbalanced-learn`
* **Visualização e Explicabilidade:** `matplotlib`, `seaborn`, `shap`
* **Ambiente:** Google Colab / Jupyter Notebook

---

## 6. Como Executar

1. Clone este repositório:
   ```bash
   git clone [https://github.com/vpm102070/deteccao-fraude-cartao.git](https://github.com/vpm102070/deteccao-fraude-cartao.git)
