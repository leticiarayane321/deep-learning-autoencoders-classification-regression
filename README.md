# Projeto 2ª Unidade: DCA3606 Inteligência Artificial (2026.2)

Projeto da disciplina **DCA3606 – Inteligência Artificial** (UFRN) que compara cinco abordagens em dois problemas com sinais temporais: um de **classificação** e um de **regressão**.

**Colaboradores:** Leticia Rayane Pereira da Silva, Pedro Augusto Ricardo de Souza, Julio dos Anjos Lucas Moura

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SEU_USUARIO/NOME_DO_REPOSITORIO/blob/main/notebooks/PROJETO_2_IA_organizado.ipynb)

---

## Problemas e datasets

| | Classificação | Regressão |
|---|---|---|
| **Dataset** | [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (id 240) | [Beijing PM2.5](https://archive.ics.uci.edu/dataset/381) (id 381) |
| **Tarefa** | Reconhecer 6 atividades físicas a partir de acelerômetro e giroscópio | Prever o PM2.5 (µg/m³) 6 h à frente, usando as últimas 24 h |
| **Entrada** | Janelas `(9, 128)` de sinais brutos | Janelas `(15, 24)` de variáveis de poluição e meteorologia |
| **Divisão** | Por voluntário (17 treino, 4 validação, 9 teste) | Cronológica (2010–2012 treino, 2013 validação, 2014 teste) |
| **Métrica principal** | F1 macro | MAE |

Os dados são **baixados automaticamente** pelo notebook, então não é preciso adicioná-los ao repositório.

## Abordagens comparadas (em cada problema)

1. **MLP**
2. **CNN 1D**
3. **ResNet 1D**
4. **Autoencoder (AE) + modelo clássico**: o encoder (treinado sem rótulos e depois congelado) gera embeddings que alimentam um Random Forest
5. **Modelo clássico sem AE**: o mesmo Random Forest sobre os atributos originais (controle)

Todas as redes foram treinadas do zero (sem transfer learning), com AdamW, early stopping e semente fixa (`SEED = 42`). Os hiperparâmetros foram escolhidos **somente pela validação**, e o conjunto de teste foi usado **uma única vez**.

Métricas principais:

$$F1_{\text{macro}}=\frac{1}{C}\sum_{c=1}^{C}\frac{2P_cR_c}{P_c+R_c},\qquad \text{MAE}=\frac{1}{m}\sum_{i=1}^{m}|y_i-\hat y_i|$$

## Principais resultados (conjunto de teste)

**Classificação (UCI HAR)**

- A **CNN 1D** teve o melhor resultado: F1 macro de 0,9274 e acurácia de 0,9264, seguida pela ResNet 1D (F1 macro de 0,9205).
- O **AE + RF** superou o RF em X: F1 macro de 0,8888 contra 0,8376.
- As maiores confusões ocorrem entre *sentado* e *em pé* e entre as atividades dinâmicas (andando, subindo e descendo escada).

**Regressão (Beijing PM2.5)**

- O **MLP** teve o melhor resultado: MAE de 34,615 µg/m³, RMSE de 55,009 µg/m³ e R² de 0,652. Ele superou a referência de persistência (MAE de 38,585 µg/m³).
- A CNN 1D ficou em segundo (MAE de 35,909 µg/m³), à frente do RF em X (36,187) e da ResNet 1D (37,496).
- O **AE + RF** não ajudou aqui: MAE de 43,751 µg/m³, contra 36,187 µg/m³ do RF em X.

## Estrutura do notebook

| Seção | Conteúdo |
|---|---|
| **COMUM** | Setup, funções de treino e arquiteturas (MLP, CNN 1D, ResNet 1D, AE) |
| **Parte A: HAR** | Dataset, EDA, divisão, redes, hiperparâmetros, AE + RF, teste final e custo |
| **Parte B: Beijing** | Os mesmos passos para o problema de regressão |
| **Parte C: Comparação** | Verificação de vazamento, custo comparável, discussão e conclusões |

**Ordem de execução:** rode a seção **COMUM** primeiro. Depois, as Partes A e B são independentes entre si.

## Como executar

**Opção 1: Google Colab (recomendado).** Clique no botão "Abrir no Colab" no topo, ative a GPU (*Ambiente de execução → Alterar tipo de ambiente de execução*) e rode as células em ordem.

**Opção 2: Localmente.**

```bash
git clone https://github.com/SEU_USUARIO/NOME_DO_REPOSITORIO.git
cd NOME_DO_REPOSITORIO
pip install -r requirements.txt
jupyter notebook notebooks/PROJETO_2_IA_organizado.ipynb
```

## Estrutura do repositório

```
.
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── PROJETO_2_IA_organizado.ipynb
```

## Tecnologias

Python · PyTorch · scikit-learn · NumPy · pandas · Matplotlib · ucimlrepo

## Referências

- Anguita, D. et al. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* UCI Machine Learning Repository.
- Chen, S. (2015). *Beijing PM2.5 Data.* UCI Machine Learning Repository. DOI: 10.24432/C5JS49 (CC BY 4.0).
