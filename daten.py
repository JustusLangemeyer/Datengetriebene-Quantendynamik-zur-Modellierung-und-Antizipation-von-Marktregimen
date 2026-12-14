import yfinance as yf   # Für den Download der Kursdaten
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture   # Gaußsches Mischmodell für die Regime
from modell import initialisiere_gamma

# Kursdaten eines Index und des VIX laden
# Standard ist der DAX, für die Bestätigung auf dem S&P 500 wird index="^GSPC" übergeben.
# Die Spalte heißt in verarbeite_daten trotzdem "dax", damit alle Skripte unverändert bleiben.
def lade_daten(start="2015-01-01", ende="2024-01-01", index="^GDAXI"):
    dax = yf.download(index, start=start, end=ende, auto_adjust=True)
    vix = yf.download("^VIX", start=start, end=ende, auto_adjust=True) # VIX als Ersatz für den VDAX
    return dax["Close"], vix["Close"]

# Rendite und realisierte Volatilität berechnen
def verarbeite_daten(dax, vix):
    df = pd.DataFrame({"dax": dax.squeeze(), "vix": vix.squeeze()}).dropna() # Nur Tage, an denen beide Werte vorliegen
    df["rendite"] = df["dax"].pct_change() # Tägliche Rendite
    df["vola"] = df["rendite"].rolling(20).std() * np.sqrt(252) # Annualisierte Volatilität über 20 Handelstage
    return df.dropna()

# GMM auf Rendite und Volatilität trainieren
def trainiere_gmm(df, n_regime=3):
    merkmale = df[["rendite", "vola"]].values
    merkmale_norm = (merkmale - merkmale.mean(axis=0)) / merkmale.std(axis=0) # Standardisierung beider Größen
    gmm = GaussianMixture(n_components=n_regime, random_state=42,
                          n_init=10, covariance_type="full")
    gmm.fit(merkmale_norm)
    reihenfolge = np.argsort(gmm.means_[:, 0]) # Sortierung nach mittlerer Rendite, damit 1 bearish und 3 bullish ist
    return gmm, reihenfolge, merkmale_norm

# A-posteriori-Wahrscheinlichkeiten in der richtigen Reihenfolge
def gmm_posterioren(gmm, merkmale_norm, reihenfolge):
    probs = gmm.predict_proba(merkmale_norm)
    return probs[:, reihenfolge]

# Dichtematrix aus den Wahrscheinlichkeiten rekonstruieren
def rekonstruiere_rho(p):
    psi = np.sqrt(np.clip(p, 1e-10, 1.0)) # Amplituden als Wurzel der Wahrscheinlichkeiten
    return np.outer(psi, psi).astype(complex) # ρ = |ψ⟩⟨ψ|, Kohärenzterme sind Wurzel(p_i · p_j)

# Übergänge zwischen den Regimen zählen und daraus Gamma schätzen
def schaetze_uebergangsmatrix(regime):
    n = np.zeros((3, 3))
    for t in range(len(regime) - 1):
        i = int(regime.iloc[t+1]) - 1 # Regime am Folgetag
        j = int(regime.iloc[t]) - 1 # Regime am aktuellen Tag
        n[i, j] += 1
    return initialisiere_gamma(n)

# Gesamte Datenpipeline ohne Aufteilung in Training und Test
def lade_und_verarbeite(start="2015-01-01", ende="2024-01-01"):
    dax, vix = lade_daten(start, ende)
    df = verarbeite_daten(dax, vix)
    gmm, reihenfolge, merkmale_norm = trainiere_gmm(df)
    probs = gmm_posterioren(gmm, merkmale_norm, reihenfolge)
    df["regime"] = np.argmax(probs, axis=1) + 1 # Wahrscheinlichstes Regime als Bezeichnung 1, 2 oder 3
    rho_obs = np.array([rekonstruiere_rho(probs[t]) for t in range(len(df))])
    gamma = schaetze_uebergangsmatrix(df["regime"])
    mu_vix = df["vix"].mean()
    sigma_vix = df["vix"].std()
    return df, gamma, mu_vix, sigma_vix, rho_obs, probs


# Datenpipeline mit Aufteilung in Training und Test
# Das GMM wird nur auf dem Trainingsanteil trainiert, die Wahrscheinlichkeiten
# der Testtage werden mit diesem GMM berechnet, damit keine Information aus
# dem Test in das Training gelangt
def lade_und_verarbeite_mit_split(start="2015-01-01", ende="2024-01-01",
                                    train_anteil=0.70):
    from empirische_analyse.split import erstelle_zeitlichen_split

    dax, vix = lade_daten(start, ende)
    df = verarbeite_daten(dax, vix)

    split = erstelle_zeitlichen_split(df, train_anteil)

    # GMM nur auf Trainingsdaten trainieren
    gmm, reihenfolge, merkmale_norm_train = trainiere_gmm(split.df_train)

    # Mittelwert und Standardabweichung für die Normierung stammen aus dem
    # Training und werden auf den Test angewendet
    merkmale_alle = df[["rendite", "vola"]].values
    merkmale_train = split.df_train[["rendite", "vola"]].values
    mean_train = merkmale_train.mean(axis=0)
    std_train = merkmale_train.std(axis=0)
    merkmale_norm_alle = (merkmale_alle - mean_train) / std_train

    probs_alle = gmm_posterioren(gmm, merkmale_norm_alle, reihenfolge)
    df["regime"] = np.argmax(probs_alle, axis=1) + 1
    rho_obs_alle = np.array([rekonstruiere_rho(probs_alle[t])
                             for t in range(len(df))])

    # Übergangsmatrix ebenfalls nur aus den Trainingsregimen schätzen
    split_neu = erstelle_zeitlichen_split(df, train_anteil)  # jetzt mit Spalte "regime"
    gamma = schaetze_uebergangsmatrix(split_neu.df_train["regime"])

    mu_vix = split.df_train["vix"].mean()
    sigma_vix = split.df_train["vix"].std()

    return {
        "df": df,
        "split": split_neu,
        "gamma": gamma,
        "mu_vix": mu_vix,
        "sigma_vix": sigma_vix,
        "rho_obs_alle": rho_obs_alle,
        "probs_alle": probs_alle,
        "gmm": gmm,
    }