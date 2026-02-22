# ╔══════════════════════════════════════════════════════════╗
# ║                                                          ║
# ║  ██╗   ██╗██╗██╗     ███████╗██╗      █████╗            ║
# ║  ██║   ██║██║██║     ██╔════╝██║     ██╔══██╗           ║
# ║  ██║   ██║██║██║     █████╗  ██║     ███████║           ║
# ║  ╚██╗ ██╔╝██║██║     ██╔══╝  ██║     ██╔══██║           ║
# ║   ╚████╔╝ ██║███████╗███████╗███████╗██║  ██║           ║
# ║    ╚═══╝  ╚═╝╚══════╝╚══════╝╚══════╝╚═╝  ╚═╝           ║
# ║                                                          ║
# ║         █████╗ ████████╗███╗   ███╗                     ║
# ║        ██╔══██╗╚══██╔══╝████╗ ████║                     ║
# ║        ███████║   ██║   ██╔████╔██║                     ║
# ║        ██╔══██║   ██║   ██║╚██╔╝██║                     ║
# ║        ██║  ██║   ██║   ██║ ╚═╝ ██║                     ║
# ║        ╚═╝  ╚═╝   ╚═╝   ╚═╝     ╚═╝  DEV                ║
# ║                                                          ║
# ╠══════════════════════════════════════════════════════════╣
# ║  > Autor  : Marcos Henrique Vilela                       ║
# ║  > Alias  : Vilela ATM DEV                               ║
# ║  > GitHub : github.com/vilelaassessoriasc-hue            ║
# ║  > Curso  : Introdução ao Data Science — SENAI LAB365    ║
# ║  > Ano    : 2026                                         ║
# ╠══════════════════════════════════════════════════════════╣
# ║  [ DATA SCIENCE ] [ PYTHON ] [ ANÁLISE EXPLORATÓRIA ]   ║
# ╚══════════════════════════════════════════════════════════╝

"""
Análise Exploratória de Dados (AED) - Dataset Titanic
Curso: Introdução ao Data Science (IP 20h A) - SENAI/SC LAB365
Autor: Marcos Henrique Vilela | Vilela ATM DEV
GitHub: github.com/vilelaassessoriasc-hue
Data: 2026
"""

# ============================================================
# 1. IMPORTAÇÃO DAS BIBLIOTECAS
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid", palette="muted")

# ============================================================
# 2. IMPORTAÇÃO DOS DADOS
# ============================================================
print("=" * 60)
print("  ANÁLISE EXPLORATÓRIA DE DADOS - TITANIC")
print("  Vilela ATM DEV | github.com/vilelaassessoriasc-hue")
print("=" * 60)

# Carrega o dataset
df = pd.read_csv("titanic_dataset.csv")

print(f"\n✅ Dataset carregado com sucesso!")
print(f"   Linhas: {df.shape[0]} | Colunas: {df.shape[1]}")

# ============================================================
# 3. COMPREENSÃO DO CONJUNTO DE DADOS
# ============================================================
print("\n" + "─" * 60)
print("  3. COMPREENSÃO DO DATASET")
print("─" * 60)
print("\n📋 Primeiras linhas:")
print(df.head())

print("\n📊 Tipos de dados e valores não-nulos:")
print(df.info())

print("\n📈 Estatísticas descritivas (variáveis numéricas):")
print(df.describe().round(2))

# ============================================================
# 4. PREPARAÇÃO E TRATAMENTO DOS DADOS
# ============================================================
print("\n" + "─" * 60)
print("  4. PREPARAÇÃO E TRATAMENTO DOS DADOS")
print("─" * 60)

# 4.1 Verificar valores nulos
print("\n🔍 Valores nulos por coluna:")
nulos = df.isnull().sum()
nulos_pct = (nulos / len(df) * 100).round(2)
nulos_df = pd.DataFrame({'Nulos': nulos, 'Percentual (%)': nulos_pct})
print(nulos_df[nulos_df['Nulos'] > 0])

# 4.2 Verificar duplicatas
duplicatas = df.duplicated().sum()
print(f"\n🔁 Linhas duplicadas: {duplicatas}")

# 4.3 Tratamento de valores nulos
# Age: preencher com mediana
mediana_age = df['Age'].median()
df['Age'].fillna(mediana_age, inplace=True)
print(f"\n✅ 'Age': valores nulos preenchidos com mediana ({mediana_age})")

# Embarked: preencher com moda
moda_embarked = df['Embarked'].mode()[0]
df['Embarked'].fillna(moda_embarked, inplace=True)
print(f"✅ 'Embarked': valores nulos preenchidos com moda ('{moda_embarked}')")

# Cabin: alta proporção de nulos — criar flag de presença de cabine
df['Cabin_Disponivel'] = df['Cabin'].notnull().astype(int)
df.drop(columns=['Cabin'], inplace=True)
print("✅ 'Cabin': substituída por flag binária 'Cabin_Disponivel'")

# 4.4 Ajustes de tipagem
df['Survived'] = df['Survived'].astype(int)
df['Pclass'] = df['Pclass'].astype(str)  # tratar como categórica

# 4.5 Criar variável de faixa etária
bins = [0, 12, 18, 35, 60, 100]
labels = ['Criança', 'Adolescente', 'Adulto Jovem', 'Adulto', 'Idoso']
df['Faixa_Etaria'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)

print("\n✅ Coluna 'Faixa_Etaria' criada com sucesso.")

# 4.6 Mapeamento legível de variáveis
df['Sexo'] = df['Sex'].map({'male': 'Masculino', 'female': 'Feminino'})
df['Sobreviveu'] = df['Survived'].map({1: 'Sim', 0: 'Não'})
df['Classe'] = df['Pclass'].map({'1': '1ª Classe', '2': '2ª Classe', '3': '3ª Classe'})

print("\n📋 Dataset tratado — primeiras linhas:")
print(df[['PassengerId','Sobreviveu','Classe','Sexo','Age','Faixa_Etaria','Fare']].head())

# ============================================================
# 5. ANÁLISE DAS VARIÁVEIS — FILTROS, ORDENAÇÕES E GROUPBY
# ============================================================
print("\n" + "─" * 60)
print("  5. ANÁLISE DAS VARIÁVEIS")
print("─" * 60)

# 5.1 Taxa geral de sobrevivência
taxa_geral = df['Survived'].mean() * 100
print(f"\n📌 Taxa geral de sobrevivência: {taxa_geral:.1f}%")

# 5.2 Sobrevivência por sexo
print("\n📌 Sobrevivência por Sexo:")
sobrev_sexo = df.groupby('Sexo')['Survived'].agg(['sum','count','mean'])
sobrev_sexo.columns = ['Sobreviventes', 'Total', 'Taxa']
sobrev_sexo['Taxa (%)'] = (sobrev_sexo['Taxa'] * 100).round(1)
print(sobrev_sexo[['Sobreviventes','Total','Taxa (%)']])

# 5.3 Sobrevivência por classe
print("\n📌 Sobrevivência por Classe:")
sobrev_classe = df.groupby('Classe')['Survived'].agg(['sum','count','mean'])
sobrev_classe.columns = ['Sobreviventes','Total','Taxa']
sobrev_classe['Taxa (%)'] = (sobrev_classe['Taxa'] * 100).round(1)
print(sobrev_classe[['Sobreviventes','Total','Taxa (%)']])

# 5.4 Sobrevivência por faixa etária
print("\n📌 Sobrevivência por Faixa Etária:")
sobrev_faixa = df.groupby('Faixa_Etaria', observed=True)['Survived'].agg(['sum','count','mean'])
sobrev_faixa.columns = ['Sobreviventes','Total','Taxa']
sobrev_faixa['Taxa (%)'] = (sobrev_faixa['Taxa'] * 100).round(1)
print(sobrev_faixa[['Sobreviventes','Total','Taxa (%)']])

# 5.5 Ordenação: top 10 passageiros com maior tarifa entre sobreviventes
print("\n📌 Top 10 sobreviventes com maior tarifa paga:")
top_fare = (df[df['Survived']==1]
            .sort_values('Fare', ascending=False)
            [['Name','Classe','Sexo','Age','Fare']]
            .head(10))
print(top_fare.to_string(index=False))

# 5.6 Correlação numérica
print("\n📌 Correlação com 'Survived':")
numericas = df[['Survived','Age','Fare','SibSp','Parch','Cabin_Disponivel']].corr()
print(numericas['Survived'].sort_values(ascending=False).round(3))

# ============================================================
# 6. VISUALIZAÇÕES GRÁFICAS
# ============================================================
print("\n" + "─" * 60)
print("  6. GERANDO VISUALIZAÇÕES...")
print("─" * 60)

os.makedirs("visualizacoes", exist_ok=True)
cores = {'Sim': '#2ecc71', 'Não': '#e74c3c'}

# --- FIGURA 1: Dashboard Principal ---
fig = plt.figure(figsize=(18, 14))
fig.suptitle('Análise Exploratória de Dados — Titanic', fontsize=20, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# Plot 1: Distribuição de Sobrevivência
ax1 = fig.add_subplot(gs[0, 0])
contagem_surv = df['Sobreviveu'].value_counts()
bars = ax1.bar(contagem_surv.index, contagem_surv.values,
               color=[cores[k] for k in contagem_surv.index], edgecolor='white', linewidth=1.5)
ax1.set_title('Distribuição de Sobrevivência', fontweight='bold')
ax1.set_ylabel('Quantidade de Passageiros')
ax1.set_xlabel('Sobreviveu?')
for bar in bars:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             f'{bar.get_height()}', ha='center', va='bottom', fontweight='bold')

# Plot 2: Sobrevivência por Sexo
ax2 = fig.add_subplot(gs[0, 1])
data_sexo = df.groupby(['Sexo','Sobreviveu']).size().unstack(fill_value=0)
data_sexo.plot(kind='bar', ax=ax2, color=[cores['Não'], cores['Sim']],
               edgecolor='white', linewidth=1.2, rot=0)
ax2.set_title('Sobrevivência por Sexo', fontweight='bold')
ax2.set_ylabel('Quantidade')
ax2.set_xlabel('')
ax2.legend(title='Sobreviveu?')

# Plot 3: Taxa de Sobrevivência por Sexo
ax3 = fig.add_subplot(gs[0, 2])
taxa_sexo = df.groupby('Sexo')['Survived'].mean() * 100
bars3 = ax3.barh(taxa_sexo.index, taxa_sexo.values,
                 color=['#3498db','#e91e8c'], edgecolor='white')
ax3.set_title('Taxa de Sobrevivência por Sexo (%)', fontweight='bold')
ax3.set_xlabel('Taxa (%)')
ax3.set_xlim(0, 100)
for bar in bars3:
    ax3.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
             f'{bar.get_width():.1f}%', va='center', fontweight='bold')

# Plot 4: Sobrevivência por Classe
ax4 = fig.add_subplot(gs[1, 0])
data_classe = df.groupby(['Classe','Sobreviveu']).size().unstack(fill_value=0)
data_classe.plot(kind='bar', ax=ax4, color=[cores['Não'], cores['Sim']],
                 edgecolor='white', linewidth=1.2, rot=0)
ax4.set_title('Sobrevivência por Classe', fontweight='bold')
ax4.set_ylabel('Quantidade')
ax4.set_xlabel('')
ax4.legend(title='Sobreviveu?')

# Plot 5: Distribuição de Idade
ax5 = fig.add_subplot(gs[1, 1])
for sobrev, grupo in df.groupby('Sobreviveu'):
    ax5.hist(grupo['Age'], bins=25, alpha=0.65, label=sobrev,
             color=cores[sobrev], edgecolor='white')
ax5.set_title('Distribuição de Idade por Sobrevivência', fontweight='bold')
ax5.set_xlabel('Idade (anos)')
ax5.set_ylabel('Frequência')
ax5.legend(title='Sobreviveu?')
ax5.axvline(df['Age'].median(), color='navy', linestyle='--', alpha=0.7, label='Mediana')

# Plot 6: Tarifa por Classe
ax6 = fig.add_subplot(gs[1, 2])
df_box = df[df['Fare'] < 300]
classes_order = ['1ª Classe','2ª Classe','3ª Classe']
data_box = [df_box[df_box['Classe']==c]['Fare'].values for c in classes_order]
bp = ax6.boxplot(data_box, labels=classes_order, patch_artist=True,
                 medianprops=dict(color='black', linewidth=2))
colors_box = ['#f39c12','#3498db','#95a5a6']
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax6.set_title('Distribuição de Tarifa por Classe', fontweight='bold')
ax6.set_ylabel('Tarifa (£)')
ax6.set_xlabel('')

# Plot 7: Sobrevivência por Faixa Etária
ax7 = fig.add_subplot(gs[2, 0])
taxa_faixa = df.groupby('Faixa_Etaria', observed=True)['Survived'].mean() * 100
bars7 = ax7.bar(taxa_faixa.index.astype(str), taxa_faixa.values,
                color=sns.color_palette("Blues_d", len(taxa_faixa)), edgecolor='white')
ax7.set_title('Taxa de Sobrevivência por Faixa Etária (%)', fontweight='bold')
ax7.set_ylabel('Taxa (%)')
ax7.set_xlabel('Faixa Etária')
ax7.set_ylim(0, 80)
for bar in bars7:
    ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Plot 8: Heatmap de correlação
ax8 = fig.add_subplot(gs[2, 1])
corr_data = df[['Survived','Age','Fare','SibSp','Parch','Cabin_Disponivel']].corr()
sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
            ax=ax8, linewidths=0.5, annot_kws={'size': 8})
ax8.set_title('Mapa de Correlação', fontweight='bold')

# Plot 9: Sobrevivência por Classe e Sexo
ax9 = fig.add_subplot(gs[2, 2])
pivot = df.groupby(['Classe','Sexo'])['Survived'].mean().unstack() * 100
pivot.plot(kind='bar', ax=ax9, color=['#3498db','#e91e8c'],
           edgecolor='white', linewidth=1.2, rot=0)
ax9.set_title('Taxa Sobrev. por Classe e Sexo (%)', fontweight='bold')
ax9.set_ylabel('Taxa (%)')
ax9.set_xlabel('')
ax9.legend(title='Sexo')
ax9.set_ylim(0, 110)

# Assinatura discreta no rodapé do dashboard
fig.text(0.99, 0.01, '[ Vilela ATM DEV ] github.com/vilelaassessoriasc-hue',
         ha='right', va='bottom', fontsize=8,
         color='#555555', fontstyle='italic',
         fontfamily='monospace')

plt.savefig("visualizacoes/dashboard_titanic.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 1 salva: visualizacoes/dashboard_titanic.png")

# --- FIGURA 2: Análise de Embarque ---
fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle('Análise por Porto de Embarque', fontsize=14, fontweight='bold')

embarque_labels = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}
df['Embarque'] = df['Embarked'].map(embarque_labels)

contagem_emb = df['Embarque'].value_counts()
axes[0].pie(contagem_emb.values, labels=contagem_emb.index, autopct='%1.1f%%',
            colors=['#3498db','#e74c3c','#f39c12'], startangle=140,
            wedgeprops={'edgecolor':'white','linewidth':1.5})
axes[0].set_title('Distribuição por Porto de Embarque')

taxa_emb = df.groupby('Embarque')['Survived'].mean() * 100
bars_emb = axes[1].bar(taxa_emb.index, taxa_emb.values,
                        color=['#3498db','#e74c3c','#f39c12'], edgecolor='white')
axes[1].set_title('Taxa de Sobrevivência por Porto (%)')
axes[1].set_ylabel('Taxa (%)')
axes[1].set_ylim(0, 80)
for bar in bars_emb:
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{bar.get_height():.1f}%', ha='center', va='bottom', fontweight='bold')

fig2.text(0.99, 0.01, '[ Vilela ATM DEV ] github.com/vilelaassessoriasc-hue',
          ha='right', va='bottom', fontsize=8,
          color='#555555', fontstyle='italic',
          fontfamily='monospace')

plt.tight_layout()
plt.savefig("visualizacoes/embarque_titanic.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 2 salva: visualizacoes/embarque_titanic.png")

# ============================================================
# 7. INSIGHTS FINAIS
# ============================================================
print("\n" + "=" * 60)
print("  7. PRINCIPAIS INSIGHTS")
print("=" * 60)

print(f"""
1. 📊 TAXA GERAL: Apenas {taxa_geral:.1f}% dos passageiros sobreviveram.

2. 👩 GÊNERO: Mulheres tiveram taxa de sobrevivência de
   {df[df['Sex']=='female']['Survived'].mean()*100:.1f}%, contra apenas
   {df[df['Sex']=='male']['Survived'].mean()*100:.1f}% dos homens — política
   'mulheres e crianças primeiro' é evidente nos dados.

3. 🎫 CLASSE SOCIAL: Passageiros da 1ª classe sobreviveram em
   {df[df['Pclass']=='1']['Survived'].mean()*100:.1f}% dos casos,
   enquanto os da 3ª classe apenas {df[df['Pclass']=='3']['Survived'].mean()*100:.1f}%.

4. 👶 CRIANÇAS: Menores de 12 anos tiveram a maior taxa de
   sobrevivência entre as faixas etárias.

5. 💰 TARIFA: Passageiros com tarifas mais altas tiveram maior
   chance de sobrevivência (correlação positiva com 'Fare').

6. 🚢 EMBARQUE: Passageiros embarcados em Cherbourg (C) tiveram
   maior taxa de sobrevivência, provavelmente por concentrar mais
   passageiros de 1ª classe.

7. 🛏️ CABINE: Ter cabine registrada (indicativo de classe mais alta)
   está positivamente correlacionado com sobrevivência.
""")

# ============================================================
# 8. ASSINATURA FINAL NO TERMINAL
# ============================================================
print("""
╔══════════════════════════════════════════════════════════╗
║  ✅ Análise concluída com sucesso!                       ║
║  > Autor  : Marcos Henrique Vilela                       ║
║  > Alias  : Vilela ATM DEV                               ║
║  > GitHub : github.com/vilelaassessoriasc-hue            ║
║  > Output : pasta 'visualizacoes/' com 2 gráficos        ║
╚══════════════════════════════════════════════════════════╝
""")
