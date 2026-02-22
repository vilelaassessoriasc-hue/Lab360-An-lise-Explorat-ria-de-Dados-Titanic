# Análise Exploratória de Dados — Titanic
**Curso:** Introdução ao Data Science (IP 20h A) — SENAI/SC LAB365  
**Atividade:** Prática Extra  
**Autor:** Marcos Henrique Vilela | Vilela ATM DEV  
**GitHub:** github.com/vilelaassessoriasc-hue  
**Linguagem:** Python 3  

---

## 📁 Estrutura do Projeto

```
titanic_eda/
├── analise_titanic.py        # Script principal de análise
├── titanic_dataset.csv       # Base de dados utilizada
├── README.md                 # Esta documentação
└── visualizacoes/
    ├── dashboard_titanic.png # Dashboard com 9 gráficos
    └── embarque_titanic.png  # Análise por porto de embarque
```

---

## 📋 Descrição das Etapas Realizadas

### 1. Importação das Bibliotecas
Foram utilizadas as bibliotecas **pandas** (manipulação e análise de dados), **numpy** (operações numéricas), **matplotlib** e **seaborn** (visualizações gráficas). A biblioteca `warnings` foi usada para suprimir alertas desnecessários durante a execução.

### 2. Importação dos Dados
O dataset público do Titanic foi carregado via `pd.read_csv()`. O conjunto contém **891 linhas e 12 colunas**, representando passageiros com atributos como: classe, nome, sexo, idade, número de familiares a bordo, tarifa paga, cabine e porto de embarque.

### 3. Compreensão do Dataset
Foram aplicados `df.head()`, `df.info()` e `df.describe()` para entender os tipos de dados, volume de registros e estatísticas descritivas básicas (média, desvio padrão, mínimo, máximo e quartis) das variáveis numéricas.

### 4. Preparação e Tratamento dos Dados

**Verificação de Nulos:**  
- `Age`: 19,87% de valores ausentes — preenchidos com a **mediana** (28 anos) para evitar distorção por outliers.  
- `Embarked`: apenas 2 valores ausentes (0,22%) — preenchidos com a **moda** ('S' = Southampton).  
- `Cabin`: 77,10% de ausência — variável transformada em flag binária `Cabin_Disponivel` (1 = possui cabine registrada, 0 = não possui), preservando a informação sem descartar a coluna.

**Verificação de Duplicatas:**  
Nenhuma linha duplicada foi encontrada no dataset.

**Ajustes de Tipagem:**  
- `Survived` mantido como inteiro (0/1) para facilitar cálculos de média diretamente como taxa de sobrevivência.  
- `Pclass` convertida para string e mapeada para labels descritivas ('1ª Classe', '2ª Classe', '3ª Classe').

**Novas Variáveis:**  
- `Faixa_Etaria`: categorização da idade em 5 grupos — Criança (0–12), Adolescente (12–18), Adulto Jovem (18–35), Adulto (35–60) e Idoso (60+).  
- `Sexo`, `Sobreviveu`, `Classe`, `Embarque`: versões com labels em português para maior legibilidade nas análises e gráficos.

### 5. Análise das Variáveis

**Filtros:** Dataset filtrado por sobreviventes, por sexo, por classe e por faixa etária para comparações segmentadas.

**Ordenações:** Top 10 passageiros sobreviventes por maior tarifa paga para identificar o perfil dos passageiros premium.

**GroupBy:** Agrupamentos realizados por `Sexo`, `Classe`, `Faixa_Etaria` e `Embarque` para calcular totais, contagens e taxas de sobrevivência por segmento.

**Correlação:** Calculada entre `Survived` e todas as variáveis numéricas disponíveis, incluindo a flag `Cabin_Disponivel`.

### 6. Visualizações Gráficas

**Figura 1 — Dashboard Principal (`dashboard_titanic.png`):**  
Dashboard com 9 gráficos em painel único, cobrindo: distribuição geral de sobrevivência, sobrevivência por sexo (contagem e taxa), sobrevivência por classe, distribuição de idades, boxplot de tarifas por classe, taxa de sobrevivência por faixa etária, mapa de correlação (heatmap) e taxa de sobrevivência cruzada por classe e sexo.

**Figura 2 — Embarque (`embarque_titanic.png`):**  
Gráfico de pizza com distribuição dos passageiros por porto de embarque e gráfico de barras com taxa de sobrevivência por porto.

---

## 💡 Principais Insights Obtidos

1. **Taxa geral de sobrevivência de apenas 38,4%** — a maioria dos passageiros não sobreviveu ao naufrágio.

2. **Gênero foi o fator mais determinante:** mulheres tiveram taxa de sobrevivência de **74,2%**, enquanto homens tiveram apenas **18,9%**, confirmando a política histórica de evacuação "mulheres e crianças primeiro".

3. **Classe social impactou diretamente as chances de sobrevivência:** passageiros da 1ª classe sobreviveram em **63,0%** dos casos; os da 2ª classe em **47,3%**; e os da 3ª classe em apenas **24,2%**, evidenciando desigualdade no acesso aos botes salva-vidas.

4. **Crianças (0–12 anos) tiveram a maior taxa de sobrevivência (57,4%)** entre todas as faixas etárias, reforçando a prioridade de evacuação. Idosos (60+) tiveram a menor taxa (26,9%).

5. **Tarifas mais altas correlacionam-se positivamente com sobrevivência (r = 0,257):** passageiros que pagaram mais — geralmente alocados em classes superiores e mais próximos dos botes — tiveram maior chance de sobreviver.

6. **Ter cabine registrada (flag `Cabin_Disponivel`) apresentou a maior correlação individual com sobrevivência (r = 0,317)**, sendo um proxy confiável do status socioeconômico do passageiro.

7. **Porto de Cherbourg (C) apresentou a maior taxa de sobrevivência**, provavelmente por ser o porto que embarcou maior proporção de passageiros de 1ª classe.

---

## ⚙️ Como Executar

**Pré-requisitos:**
```bash
pip install pandas numpy matplotlib seaborn
```

**Execução:**
```bash
python analise_titanic.py
```

As visualizações serão salvas automaticamente na pasta `visualizacoes/`.

---

## 📦 Bibliotecas Utilizadas

| Biblioteca   | Versão Recomendada | Finalidade                          |
|--------------|--------------------|-------------------------------------|
| pandas       | ≥ 1.3              | Manipulação e análise de dados      |
| numpy        | ≥ 1.20             | Operações numéricas                 |
| matplotlib   | ≥ 3.4              | Construção de gráficos              |
| seaborn      | ≥ 0.11             | Visualizações estatísticas avançadas|

---

*Projeto desenvolvido como atividade prática extra do curso Introdução ao Data Science — SENAI/SC LAB365.*
