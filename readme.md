# Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto prático de detecção de fraude em transações reais de cartão de crédito, cobrindo o pipeline completo em Python: coleta direta dos dados via URL, análise exploratória, preparação sem vazamento de dados (*data leakage*), comparação de modelos, balanceamento (*undersampling* e *oversampling*), ajuste de limiar de decisão, otimização com `GridSearchCV` e explicabilidade com **SHAP**.

## 1. O Problema e por que o Desbalanceamento Muda a Avaliação

O conjunto de dados contém **284.807 transações** (31 colunas e nenhum valor nulo), com **284.315 transações normais (`99,8273%`)** e apenas **492 fraudes (`0,1727%`)**.

Em um cenário assim, **a acurácia engana**: um modelo ingênuo que sempre responde *"não é fraude"* atingiria **99,83% de acurácia**, mas deixaria passar **100% das fraudes**. Por isso, a avaliação sai da acurácia e foca nas métricas da **classe de fraude (`Class = 1`)**:

- **Recall (Revocação):** proporção de fraudes reais que o modelo conseguiu capturar (reduz prejuízo financeiro por falsos negativos).
- **Precisão (Precision):** proporção de alertas que eram realmente fraude (evita bloqueios indevidos de clientes por falsos positivos).
- **F1-Score:** média harmônica entre Precisão e Recall.
- **PR-AUC (Average Precision):** resume a curva Precision-Recall, sendo muito mais útil do que a curva ROC em bases altamente desbalanceadas.

> **Fonte dos dados:** os dados são carregados diretamente pela URL oficial `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv` via `pd.read_csv(url)` e **não estão incluídos neste repositório** (o arquivo tem ~150 MB, acima do limite de 100 MB do GitHub).

## 2. Preparação dos Dados e Feature Engineering

1. **Log do valor:** criação da variável `Amount_log = np.log1p(df["Amount"])` para reduzir a assimetria dos valores monetários (lidando corretamente com transações de valor zero).
2. **Divisão estratificada:** `train_test_split(..., test_size=0.3, stratify=y, random_state=42)`, mantendo **0,173%** de fraudes em ambos os conjuntos:
   - **Treino:** 199.364 transações (344 fraudes)
   - **Teste:** 85.443 transações (148 fraudes)
3. **Padronização sem *data leakage*:** o `StandardScaler` foi encapsulado dentro de um `Pipeline` (ajustado apenas no treino), e não aplicado ao dataset inteiro antes do split.
4. **Balanceamento só no treino:** tanto `RandomUnderSampler` quanto `SMOTE` foram aplicados dentro de um `imblearn.pipeline.Pipeline`, garantindo que o conjunto de teste permanecesse fiel à distribuição real do problema.

## 3. Comparação dos Modelos (Classe de Fraude — `Class = 1`)

Todos os resultados abaixo foram medidos no conjunto de teste real e desbalanceado (85.443 transações, 148 fraudes), ordenados pelo **F1-Score** e **Recall**:

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost `scale_pos_weight=10` (limiar 0.5) | 0,7770 | 0,9274 | **0,8456** | 0,9680 | **0,8385** |
| XGBoost `scale_pos_weight=10` (limiar 0.3) | 0,7770 | 0,9055 | 0,8364 | 0,9680 | 0,8385 |
| XGBoost GridSearch (limiar 0.5) | 0,8176 | 0,6798 | 0,7423 | 0,9626 | 0,6749 |
| Random Forest Balanced (limiar 0.5) | 0,7973 | 0,6667 | 0,7262 | 0,9601 | 0,7923 |
| Logistic Regression (limiar 0.3) | 0,6554 | 0,7951 | 0,7185 | 0,9569 | 0,7077 |
| Logistic Regression (limiar 0.5) | 0,6149 | 0,8585 | 0,7165 | 0,9569 | 0,7077 |
| Random Forest Balanced (limiar 0.3) | 0,8446 | 0,4281 | 0,5682 | 0,9601 | 0,7923 |
| Logistic Regression + SMOTE (limiar 0.5) | **0,8784** | 0,0625 | 0,1167 | 0,9668 | 0,7077 |
| Logistic Regression + Undersampling (limiar 0.5) | **0,8784** | 0,0589 | 0,1104 | **0,9712** | 0,5699 |

### Principais observações
- O **XGBoost (`scale_pos_weight=10`)** obteve o melhor equilíbrio geral (F1 = `0,8456` e PR-AUC = `0,8385`).
- O **GridSearchCV** (focado em `scoring="recall"`, `cv=3` estratificado) encontrou `{'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 50, 'scale_pos_weight': 20}`, atingindo Recall médio de `0,8546` na validação cruzada e `0,8176` no teste.
- **Undersampling e SMOTE** atingiram o maior Recall (`0,8784`), mas derrubaram drasticamente a Precisão (`0,0589` e `0,0625`), gerando muitos alarmes falsos em produção.

## 4. Limiar de Decisão e Explicabilidade com SHAP

### Limiar de decisão (`0,5` vs. `0,3`)
- Na **Regressão Logística**, baixar o limiar de `0,5` para `0,3` elevou o Recall de `0,6149` para `0,6554` (e F1 de `0,7165` para `0,7185`), reduzindo a Precisão de `0,8585` para `0,7951`.
- No **Random Forest Balanced**, o limiar `0,3` subiu o Recall de `0,7973` para `0,8446`, mas derrubou a Precisão de `0,6667` para `0,4281`.
- No **XGBoost (`spw=10`)**, a tabela de trade-off de `0,1` a `0,9` mostrou que o limiar `0,5` manteve o mesmo Recall de `0,3` (`0,7770`), porém com Precisão maior (`0,9274` vs. `0,9055`) e menos alertas falsos (`124` vs. `127` alertas totais). Para priorizar ainda mais captura de fraudes, o limiar `0,1` atingiu Recall de `0,8041` com Precisão de `0,8561`.

### O que o SHAP mostrou
A análise com `shap.TreeExplainer` no modelo XGBoost otimizado (amostra de 200 transações do teste, incluindo 30 fraudes reais) mostrou que as variáveis de maior impacto médio absoluto nas decisões foram:

1. `V14` (`1,1008`)
2. `V4` (`0,8892`)
3. `V12` (`0,2394`)
4. `V17` (`0,2030`)
5. `V10` (`0,1656`)
6. `V21` (`0,0994`)
7. `Amount` (`0,0642`)

O notebook também inclui o gráfico *beeswarm* (direção do impacto de cada variável) e um gráfico *waterfall* explicando individualmente uma transação fraudulenta real.

## 5. O Que Foi Mudado e Evoluído em Relação ao Código Inicial / Expert

- **Correção de bugs:** `np.loglp` corrigido para `np.log1p`, `from sklearning.preprocessing` corrigido para `from sklearn.preprocessing`, e remoção do parâmetro depreciado `use_label_encoder=False` no XGBoost moderno (`3.x`).
- **Prevenção de *data leakage*:** `StandardScaler`, `RandomUnderSampler` e `SMOTE` passaram a rodar exclusivamente dentro de `Pipeline` / `ImbPipeline` após o `train_test_split` estratificado.
- **Comparação real entre undersampling e oversampling:** os dois métodos foram efetivamente treinados e comparados no conjunto de teste real.
- **Random Forest em Pipeline com ajuste de limiar:** testado nos limiares `0,5` e `0,3`.
- **Grade ampliada no `GridSearchCV`:** inclusão de `learning_rate` e `scale_pos_weight` com validação cruzada estratificada (`StratifiedKFold`).
- **Visualizações mais informativas:** matrizes de confusão lado a lado, curvas ROC e PR comparativas no mesmo eixo, gráfico de importância com os nomes reais das variáveis (em vez de índices numéricos) e gráficos *bar*, *beeswarm* e *waterfall* do SHAP.
- **Tabela consolidada:** todos os 9 experimentos reunidos em um único DataFrame e gráfico comparativo.

## 6. Como Executar

1. Faça upload do arquivo `deteccao_fraude_cartao_credito.ipynb` no **Google Colab** (ou abra localmente com Jupyter).
2. Execute as células em ordem (`Ambiente de execução` → `Executar tudo`).
3. O dataset será carregado automaticamente pela URL oficial.

## 7. Arquivos do Repositório

- `deteccao_fraude_cartao_credito.ipynb` — Notebook completo, executado de ponta a ponta com todas as saídas, tabelas e gráficos salvos.
- `README.md` — Documentação do problema, metodologia, resultados e melhorias implementadas.

---
*Sugestão de nome para o repositório público no GitHub:* `deteccao-fraude-cartao-credito`
