# deteccao-fraude-cartao
# Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto desenvolvido para o desafio da DIO com foco em detecção de fraudes em transações reais de cartão de crédito, priorizando métricas adequadas a bases altamente desbalanceadas e explicabilidade do modelo.

## 1. O Problema e por que a Acurácia Engana
A base contém **284.807 transações**, das quais apenas **492 (0,172%) são fraudes**. Em um cenário com 99,83% de transações legítimas, um modelo que classifica tudo como normal atinge **99,83% de acurácia**, mas não detecta nenhuma fraude.

Por isso, a avaliação foi focada na classe positiva (`Class = 1`):
* **Recall (Sensibilidade):** proporção de fraudes reais capturadas pelo modelo (prioridade para evitar perdas financeiras).
* **Precisão:** proporção de alertas bloqueados que realmente eram fraude (controla o atrito com clientes legítimos).
* **F1-Score e PR-AUC:** equilibram Recall e Precisão sem sofrer distorção pelo grande volume de transações normais.

## 2. Preparação dos Dados
* **Leitura via URL:** carregamento direto pelo link oficial da base, sem incluir arquivos acima de 100 MB no repositório.
* **Engenharia de atributos:** aplicação de transformação logarítmica (`np.log1p`) em `Amount` para suavizar outliers e extração da variável `Hour` a partir de `Time`.
* **Divisão estratificada e padronização:** separação entre treino (80%) e teste (20%) com `stratify=y` para manter a taxa de 0,17% de fraudes em ambos os conjuntos, seguida de `StandardScaler` ajustado exclusivamente nos dados de treino para evitar *data leakage*.

## 3. Comparação entre os Modelos (Classe Fraude = 1)
*(Preencha com os valores da tabela gerada na Etapa 4 do notebook)*

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` |
| Random Forest (Balanced) | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` |
| XGBoost (Weighted) | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` | `[0.XXXX]` |

## 4. Ajuste de Limiar de Decisão e Explicabilidade (SHAP)
* **Otimização e Limiar (`0,30`):** o `StandardScaler` e o `RandomForestClassifier` foram encapsulados em um `Pipeline` ajustado com foco em `recall`. Ao reduzir o limiar de decisão padrão de `0,50` para `0,30`, o Recall da fraude subiu de `[0.XXXX]` para `[0.XXXX]`, aumentando a captura de golpes com impacto controlado nos falsos positivos.
* **Explicabilidade com SHAP:** a análise global (*Summary Plot*) e individual (*Waterfall Plot*) mostrou que componentes como `V14`, `V17`, `V12` e `V10` são os principais fatores que elevam a probabilidade de uma transação ser classificada como fraude.

## 5. O que foi modificado em relação à aula base
1. **Variável temporal (`Hour`):** criação do horário da transação a partir de `Time` para capturar padrões de comportamento ao longo do dia.
2. **Random Forest no Pipeline com corte `0,30`:** integração do modelo baseado em árvores no `Pipeline` antes da calibração do limiar de probabilidade.
3. **Comparativo de rebalanceamento:** experimento adicional comparando *Random Undersampling* e *SMOTE (Oversampling)* para avaliar empiricamente o impacto no Recall e na Precisão.
