"""Nome script: prova_esame_ml.py
Autore: Danilo Lommi
Data: 26/05/2026
Versione: 1.0
Descrizione: prova esame ml cluster e regressione lineare 
Licenza:MIT.
"""




import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from matplotlib.patches import Patch


df = pd.read_csv('StudentsPerformance.csv')
X_cluster = df[['math score', 'reading score']].values

# Creazione Cluster (3 profili)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_cluster)

# Ordinamento cluster per performance (per avere colori coerenti)
cluster_order = df.groupby('cluster')[['math score', 'reading score']].mean().sum(axis=1).sort_values().index
mappa_nomi = {cluster_order[0]: 'Profilo Supporto', 
              cluster_order[1]: 'Profilo Standard', 
              cluster_order[2]: 'Profilo Eccellenza'}
df['nome_cluster'] = df['cluster'].map(mappa_nomi)

# Configurazione estetica
ordine_nomi = ['Profilo Supporto', 'Profilo Standard', 'Profilo Eccellenza']
colori_palette = ["#ff7675", "#74b9ff", "#55efc4"] # Rosso, Blu, Verde
colori_dict = dict(zip(ordine_nomi, colori_palette))

# Creiamo una griglia: sopra la regressione, sotto i due boxplot
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(2, 2)

# --- GRAFICO 1: REGRESSIONE LINEARE (In alto, occupa tutta la riga) ---
ax1 = fig.add_subplot(gs[0, :])
for nome in ordine_nomi:
    dati_c = df[df['nome_cluster'] == nome]
    X_reg = dati_c[['math score']].values
    y_reg = dati_c['reading score'].values
    
    reg = LinearRegression().fit(X_reg, y_reg)
    r2 = r2_score(y_reg, reg.predict(X_reg))
    
    ax1.scatter(X_reg, y_reg, color=colori_dict[nome], alpha=0.5, label=f'{nome} (R²={r2:.2f})')
    x_range = np.array([[X_reg.min()], [X_reg.max()]])
    ax1.plot(x_range, reg.predict(x_range), color=colori_dict[nome], linewidth=3)

ax1.set_title('Relazione Matematica vs Lettura per Profilo', fontsize=16, fontweight='bold')
ax1.set_xlabel('Voto Matematica')
ax1.set_ylabel('Voto Lettura')
ax1.legend(loc='upper left')

# --- GRAFICO 2: BOXPLOT MATEMATICA (In basso a sinistra) ---
ax2 = fig.add_subplot(gs[1, 0])
sns.boxplot(x='nome_cluster', y='math score', data=df, order=ordine_nomi, palette=colori_palette, ax=ax2, width=0.5)
sns.stripplot(x='nome_cluster', y='math score', data=df, order=ordine_nomi, color=".3", size=2, alpha=0.3, jitter=True, ax=ax2)
ax2.set_title('📊 Distribuzione MATEMATICA', fontsize=14, fontweight='bold')
ax2.set_ylabel('Punteggio')

# --- GRAFICO 3: BOXPLOT LETTURA (In basso a destra) ---
ax3 = fig.add_subplot(gs[1, 1])
sns.boxplot(x='nome_cluster', y='reading score', data=df, order=ordine_nomi, palette=colori_palette, ax=ax3, width=0.5)
sns.stripplot(x='nome_cluster', y='reading score', data=df, order=ordine_nomi, color=".3", size=2, alpha=0.3, jitter=True, ax=ax3)
ax3.set_title('📖 Distribuzione LETTURA', fontsize=14, fontweight='bold')
ax3.set_ylabel('Punteggio')


legenda_manuale = [
    Patch(facecolor=colori_palette[0], label='Profilo Supporto: Voti bassi (Area critica)'),
    Patch(facecolor=colori_palette[1], label='Profilo Standard: Performance medie'),
    Patch(facecolor=colori_palette[2], label='Profilo Eccellenza: Performance alte'),
    plt.Line2D([0], [0], color='black', lw=2, label='Linea interna: Mediana (voto centrale)'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='.3', label='Puntini: Singoli studenti reali')
]

fig.legend(handles=legenda_manuale, loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=11, frameon=True, shadow=True)

plt.tight_layout(rect=[0, 0.08, 1, 0.95])
plt.show()
"""plt.savefig('analisi_studenti.png', dpi=300, bbox_inches='tight')
plt.show()"""

print("\n" + "="*60)
print("REPORT ANALISI INTEGRATA: K-MEANS + REGRESSIONE")
print("="*60)
report = df.groupby('nome_cluster')[['math score', 'reading score']].mean().reindex(ordine_nomi)
print(report)
print("\nSuggerimento: Il modello mostra che gli studenti del 'Profilo Supporto'")
print("beneficerebbero di interventi mirati sia in logica che in comprensione.")
