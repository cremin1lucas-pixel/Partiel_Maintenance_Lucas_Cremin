# -*- coding: utf-8 -*-
# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""
Démonstration de Maintenance Prédictive - Dataset NASA C-MAPSS (train_FD001.txt)
Regroupe les outils du TD1 (Traitement du signal), TP2 (PCA & Outliers) et TP1 (Classification).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import signal
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ==============================================================================
# ÉTAPE 1 : CHARGEMENT ET PRÉPARATION DES DONNÉES
# ==============================================================================
def etape1_charger_donnees(chemin_fichier="train_FD001.txt", seuil_fin_vie=30):
    print("\n--- ÉTAPE 1 : Chargement et préparation des données ---")
    
    # Noms des 26 colonnes du dataset NASA C-MAPSS
    colonnes = ['id_moteur', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
    df = pd.read_csv(chemin_fichier, sep=r'\s+', header=None, names=colonnes)
    
    # Calcul du cycle max (panne) pour chaque moteur afin de créer l'étiquette 'etat'
    # 0 = Moteur sain, 1 = Défaut / Fin de vie (les 30 derniers cycles avant la panne)
    max_cycles = df.groupby('id_moteur')['cycle'].transform('max')
    df['RUL'] = max_cycles - df['cycle']  # Remaining Useful Life (cycles restants)
    df['etat'] = (df['RUL'] <= seuil_fin_vie).astype(int)
    
    # Sélection automatique des capteurs utiles (on retire les capteurs constants)
    tous_capteurs = [f's{i}' for i in range(1, 22)]
    capteurs_utiles = [c for c in tous_capteurs if df[c].std() > 1e-5]
    
    print(f"Données chargées : {len(df)} cycles pour {df['id_moteur'].nunique()} moteurs.")
    print(f"Capteurs conservés ({len(capteurs_utiles)}) : {capteurs_utiles}")
    print(f"Répartition -> Sains (0): {(df['etat']==0).sum()} | Défauts (1): {(df['etat']==1).sum()}")
    
    return df, capteurs_utiles


# ==============================================================================
# ÉTAPE 2 : TRAITEMENT DU SIGNAL SUR UN MOTEUR (OUTILS DU TD1)
# ==============================================================================
def etape2_traitement_signal(df, id_moteur=1, capteur='s11'):
    print(f"\n--- ÉTAPE 2 : Traitement du signal (Moteur {id_moteur}, Capteur {capteur}) ---")
    
    moteur = df[df['id_moteur'] == id_moteur].reset_index(drop=True)
    t = moteur['cycle'].values
    y = moteur[capteur].values
    
    # 1. Moyenne et écart-type sur fenêtre glissante (boucle for + np.mean / np.std)
    fenetre = 15
    moy_glissante = np.zeros(len(y))
    std_glissant = np.zeros(len(y))
    
    for i in range(len(y)):
        debut = max(0, i - fenetre + 1)
        moy_glissante[i] = np.mean(y[debut:i+1])
        std_glissant[i] = np.std(y[debut:i+1])
        
    # 2. Filtre passe-bas IIR de Butterworth d'ordre 4
    b, a = signal.butter(N=4, Wn=0.1, btype='low')
    y_filtre = signal.filtfilt(b, a, y)
    
    # Visualisation : Signal brut vs Filtrage + Écart-type + Histogramme
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    
    # Graphique 1 : Signal brut, moyenne glissante et Butterworth
    axes[0].plot(t, y, color='lightgray', label='Signal brut bruité')
    axes[0].plot(t, moy_glissante, color='blue', label=f'Moyenne glissante (N={fenetre})')
    axes[0].plot(t, y_filtre, color='red', linewidth=2, label='Filtre Butterworth (ordre 4)')
    axes[0].set_title(f"Moteur {id_moteur} - Détection de dérive sur le capteur {capteur}")
    axes[0].set_xlabel("Cycles")
    axes[0].set_ylabel("Valeur capteur")
    axes[0].legend()
    axes[0].grid(True)
    
    # Graphique 2 : Écart-type glissant (augmentation du bruit / instabilité)
    axes[1].plot(t, std_glissant, color='purple', label='Écart-type glissant')
    axes[1].set_title("Évolution de l'écart-type glissant (instabilité avant panne)")
    axes[1].set_xlabel("Cycles")
    axes[1].set_ylabel("Écart-type")
    axes[1].legend()
    axes[1].grid(True)
    
    # Graphique 3 : Histogramme Sain vs Défaut avec lignes verticales sur les moyennes
    sain = moteur[moteur['etat'] == 0][capteur]
    defaut = moteur[moteur['etat'] == 1][capteur]
    axes[2].hist(sain, bins=20, alpha=0.6, color='green', label='Sain (début/milieu de vie)')
    axes[2].hist(defaut, bins=20, alpha=0.6, color='red', label='Défaut (fin de vie)')
    axes[2].axvline(sain.mean(), color='darkgreen', linestyle='--', linewidth=2, label=f'Moyenne Sain ({sain.mean():.2f})')
    axes[2].axvline(defaut.mean(), color='darkred', linestyle='--', linewidth=2, label=f'Moyenne Défaut ({defaut.mean():.2f})')
    axes[2].set_title("Histogramme des distributions (Sain vs Défaut)")
    axes[2].legend()
    
    plt.tight_layout()
    plt.show()


# ==============================================================================
# ÉTAPE 3 : RÉDUCTION DE DIMENSION PAR PCA (OUTILS DU TP2)
# ==============================================================================
def etape3_pca(df, capteurs_utiles):
    print("\n--- ÉTAPE 3 : Réduction de dimension (PCA) ---")
    
    # Centrage et normalisation des capteurs
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[capteurs_utiles])
    
    # PCA à 3 composantes (pour la classification) et affichage des 2 premières
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)
    
    var_exp = pca.explained_variance_ratio_ * 100
    print(f"Variance expliquée par PC1, PC2, PC3 : {var_exp[0]:.1f}%, {var_exp[1]:.1f}%, {var_exp[2]:.1f}% (Total: {var_exp.sum():.1f}%)")
    
    # Affichage 2D + Vecteurs propres
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df['etat'], palette={0: 'royalblue', 1: 'crimson'}, alpha=0.5, s=15)
    
    # Tracé des vecteurs propres des 5 capteurs les plus influents
    coeff = pca.components_.T
    for i in range(min(5, len(capteurs_utiles))):
        plt.arrow(0, 0, coeff[i, 0]*8, coeff[i, 1]*8, color='black', alpha=0.8, head_width=0.2)
        plt.text(coeff[i, 0]*8.8, coeff[i, 1]*8.8, capteurs_utiles[i], color='black', fontweight='bold')
        
    plt.title("Projection PCA 2D des cycles moteur et vecteurs propres")
    plt.xlabel(f"PC1 ({var_exp[0]:.1f}%)")
    plt.ylabel(f"PC2 ({var_exp[1]:.1f}%)")
    plt.grid(True)
    plt.show()
    
    return X_scaled, X_pca


# ==============================================================================
# ÉTAPE 4 : DÉTECTION D'ANOMALIES & CLUSTERING NON SUPERVISÉ (TP2 + TP1)
# ==============================================================================
def etape4_non_supervise(X_scaled, X_pca):
    print("\n--- ÉTAPE 4 : Détection d'anomalies (Isolation Forest, LOF) et K-Means ---")
    
    # 1. Isolation Forest
    iso = IsolationForest(contamination=0.10, random_state=42)
    outliers_iso = iso.fit_predict(X_scaled)
    
    # 2. Local Outlier Factor (LOF)
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.10)
    outliers_lof = lof.fit_predict(X_scaled)
    
    # 3. K-Means (2 clusters : Sain vs Dégradé) sur les données PCA
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters_km = kmeans.fit_predict(X_pca[:, :2])
    
    print(f"Anomalies détectées par Isolation Forest : {np.sum(outliers_iso == -1)}")
    print(f"Anomalies détectées par LOF              : {np.sum(outliers_lof == -1)}")
    
    # Visualisation comparative sur l'espace PCA 2D
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=outliers_iso, palette={1: 'steelblue', -1: 'orange'}, alpha=0.5, s=15, ax=axes[0])
    axes[0].set_title("Détection d'anomalies : Isolation Forest (-1 = Anomalie)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters_km, palette='viridis', alpha=0.5, s=15, ax=axes[1])
    axes[1].scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='red', s=150, marker='X', label='Centroïdes')
    axes[1].set_title("Clustering non supervisé : K-Means (k=2)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()


# ==============================================================================
# ÉTAPE 5 : CLASSIFICATION SUPERVISÉE ET COMPARAISON (OUTILS DU TP1)
# ==============================================================================
def etape5_classification(X_pca, y):
    print("\n--- ÉTAPE 5 : Classification supervisée (sur PCA 3D) ---")
    
    # Séparation Entraînement (70%) / Test (30%)
    X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.3, random_state=42, stratify=y)
    
    modeles = {
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Arbre de décision": DecisionTreeClassifier(max_depth=3, random_state=42),
        "LDA": LinearDiscriminantAnalysis(),
        "QDA": QuadraticDiscriminantAnalysis(),
        "SVM (RBF)": SVC(kernel='rbf', random_state=42)
    }
    
    resultats = {}
    for nom, modele in modeles.items():
        modele.fit(X_train, y_train)
        y_pred = modele.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        resultats[nom] = acc
        print(f"Précision {nom:20s} : {acc:.2f} %")
        
    # Visualisation 1 : L'arbre de décision (très parlant à l'oral)
    plt.figure(figsize=(12, 6))
    plot_tree(modeles["Arbre de décision"], feature_names=['PC1', 'PC2', 'PC3'], class_names=['Sain', 'Défaut'], filled=True, rounded=True)
    plt.title("Arbre de décision (profondeur 3) sur les composantes PCA")
    plt.show()
    
    # Visualisation 2 : Frontière de décision du SVM en 2D (PC1, PC2)
    svm_2d = SVC(kernel='rbf', random_state=42).fit(X_train[:, :2], y_train)
    
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    
    plt.figure(figsize=(10, 6))
    plt.contourf(xx, yy, Z, alpha=0.25, cmap='coolwarm')
    sns.scatterplot(x=X_test[:, 0], y=X_test[:, 1], hue=y_test, palette={0: 'blue', 1: 'red'}, alpha=0.6, s=20)
    plt.title("Frontière de décision SVM (2D sur PC1 et PC2)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()


# ==============================================================================
# EXÉCUTION PRINCIPALE
# ==============================================================================
if __name__ == "__main__":
    # 1. Chargement
    df, capteurs_utiles = etape1_charger_donnees("train_FD001.txt", seuil_fin_vie=30)
    
    # 2. Traitement du signal (TD1)
    etape2_traitement_signal(df, id_moteur=1, capteur='s11')
    
    # 3. Réduction de dimension PCA (TP2)
    X_scaled, X_pca = etape3_pca(df, capteurs_utiles)
    
    # 4. Non supervisé : Isolation Forest, LOF, K-Means (TP2 + TP1)
    etape4_non_supervise(X_scaled, X_pca)
    
    # 5. Supervisé : KNN, Arbre, LDA, QDA, SVM (TP1)
    etape5_classification(X_pca, df['etat'].values)