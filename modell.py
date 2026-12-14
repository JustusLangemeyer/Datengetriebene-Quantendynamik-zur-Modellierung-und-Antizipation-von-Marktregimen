import numpy as np   # Für Matrizenoperationen
from scipy.linalg import expm   # Matrizenexponentialfunktion

# Basiszustände
e1 = np.array([1, 0, 0]) # Bearish
e2 = np.array([0, 1, 0]) # Neutral
e3 = np.array([0, 0, 1]) # Bullish

# Übergangsoperatoren definieren
def E(i, j):
    op = np.zeros((3, 3), dtype=complex)
    op[i-1, j-1] = 1 # Einzige Eins an Position (i, j), beschreibt den Übergang von Regime j nach Regime i
    return op

übergänge = [(2,1), (1,2), (3,2), (2,3), (3,1), (1,3)] # Alle sechs möglichen Regimewechsel
E_operatoren = {(i,j): E(i,j) for (i,j) in übergänge}

# Initialisierung der Dichtematrix
def initialisiere_dichtematrix(p1, p2, p3):
    assert abs(p1 + p2 + p3 - 1) < 1e-10 # prüft, dass die Spur der Dichtematrix 1 ist (p1 + p2 + p3 = 1, inklusive Rundungen)
    return np.diag([p1, p2, p3]).astype(complex) # Diagonale Matrix mit den übergebenen Wahrscheinlichkeiten wird erzeugt

# Kommutator aus der Von-Neumann Gleichung
def kommutator(A, B):
    return A @ B - B@ A # Matrizenmultiplikation [H, ρ] = Hρ - ρH

# Dissipator (Einzelner Term der Lindblad-Dynamik)
def dissipator_term(L, rho):
    return L @ rho @ L.conj().T - 0.5 * L.conj().T @ L @ rho -0.5 * rho @ L.conj().T @ L # Zusammensetzung der 3 Terme

# Vollständiger Dissipator
def dissipator(rho, L_operatoren):
    return sum(dissipator_term(L, rho) for L in L_operatoren) # Addition aller Lindblad Terme zu einem vollständigen Dissipator

# Lindblad Operator
def lindblad_operatoren(gamma_ij, rho_jj, g_vol, E_ij):
    return np.sqrt(gamma_ij * rho_jj) * g_vol * E_ij # L_ij = Wurzel(γ_ij · ρ_jj) · g(Vol) · E_ij

# Zähler für die Prüfung der Positivität (wie oft ein Diagonaleintrag rechnerisch negativ wird)
positivitaet_zaehler = {"negativ": 0, "gesamt": 0}

# Erstellung aller 6 Lindblad Operatoren
# Rechnerisch leicht negative Diagonaleinträge werden auf 0 gesetzt, da die Wurzel sonst nicht definiert ist
def alle_lindblad_operatoren(gamma, rho, g_vol):
    diagonale = np.diag(rho).real
    positivitaet_zaehler["gesamt"] += 1
    if np.any(diagonale < 0):
        positivitaet_zaehler["negativ"] += 1
    diagonale = np.maximum(diagonale, 0.0)
    return [lindblad_operatoren(gamma[i,j], diagonale[j], g_vol, E_operatoren[(i+1,j+1)])
            for (i,j) in np.ndindex(3,3) if i != j] # Diagonale wird ausgelassen, da sie keinen Übergang beschreibt

# Gamma erstellen (Übergangshäufigkeiten)
def initialisiere_gamma(n):
    gamma = np.zeros((3, 3))
    for j in range(3):
        summe = sum(n[i, j] for i in range(3) if i != j) # Alle Übergänge, die aus Regime j herausführen
        for i in range(3):
            if i != j:
                gamma[i,j] = n[i,j] / summe # Anteil der Übergänge von j nach i
    return gamma

# Gamma als Übergangsraten pro Tag
# Übergänge von j nach i geteilt durch die Anzahl der Tage im Regime j (einschließlich der Tage,
# an denen das Regime gleich bleibt).
# Pseudozählung: Jeder der neun möglichen Übergänge wird so behandelt, als wäre er zusätzlich
# pseudozaehlung-mal beobachtet worden (Laplace-Glättung bei 1). Ohne sie wird ein Regime, das im
# Training nie verlassen wird, absorbierend, weil seine Austrittsraten exakt 0 sind.
def initialisiere_gamma_raten(n, pseudozaehlung=0.0):
    n = n + pseudozaehlung
    gamma = np.zeros((3, 3))
    for j in range(3):
        tage_in_j = n[:, j].sum() # Alle Tage in Regime j, auf die noch ein Tag folgt
        if tage_in_j == 0:
            continue
        for i in range(3):
            if i != j:
                gamma[i,j] = n[i,j] / tage_in_j
    return gamma

# Schockstärke berechnen
def schockstaerke(vol_t, mu_vol, sigma_vol):
    return (vol_t - mu_vol)/sigma_vol +1 # Abweichung wird standardisiert und um 1 verschoben

# Von-Neumann Gleichung kohärenter Term
def kohaerente_entwicklung(H, rho):
    return -1j * kommutator(H, rho) # -i[H, ρ]

# Vollständige Lindbladgleichung
def lindblad(rho, H, gamma, g_vol):
    L_ops = alle_lindblad_operatoren(gamma, rho, g_vol)
    return kohaerente_entwicklung(H, rho) + dissipator(rho, L_ops) # -i[H, ρ] + D(ρ)

# RK4 Zeitentwicklung
def zeitschritt_rk4(rho, H, gamma, g_vol, dt=0.01):
    k1 = lindblad(rho, H, gamma, g_vol)
    k2 = lindblad(rho + 0.5*dt*k1, H, gamma, g_vol)
    k3 = lindblad(rho + 0.5*dt*k2, H, gamma, g_vol)
    k4 = lindblad(rho + dt*k3, H, gamma, g_vol)
    rho_neu = rho + (dt/6) * (k1 + 2*k2 + 2*k3 + k4) # Gewichtete Mittelung der vier Steigungen
    rho_neu = (rho_neu + rho_neu.conj().T) / 2 # Hermitizität wird erzwungen, damit sich Rundungsfehler nicht aufsummieren
    rho_neu = rho_neu / np.trace(rho_neu) # Spur wird wieder auf 1 normiert
    if not np.all(np.isfinite(rho_neu)): # Falls ungültige Werte entstehen, bleibt der alte Zustand erhalten
        return rho
    return rho_neu


# Entwicklung über genau einen Handelstag (eine Zeiteinheit, wie in der Kalibrierung von H*)
# Mindestens 100 Teilschritte. Bei großem H* oder starken Schocks werden es mehr, damit das
# RK4-Verfahren stabil bleibt (Schrittweite mal Stärke des Generators höchstens 1). Die Gesamtzeit bleibt ein Tag.
# Bei nur_diagonale=True wird nach jedem Teilschritt die Kohärenz entfernt (Ablation)
def entwickle_einen_tag(rho, H, gamma, g_vol, schritte_pro_tag=100, nur_diagonale=False):
    staerke = 2 * np.linalg.norm(H, 2) + 2 * g_vol**2 * gamma.sum() # Obere Schranke für die Stärke des Lindblad-Generators
    schritte = int(min(max(schritte_pro_tag, np.ceil(staerke)), 100000))
    dt = 1.0 / schritte
    for _ in range(schritte):
        rho = zeitschritt_rk4(rho, H, gamma, g_vol, dt)
        if nur_diagonale:
            rho = np.diag(np.diag(rho).real).astype(complex)
    return rho

# Simulation über mehrere Zeitschritte
def simuliere(rho0, H, gamma, g_vol_reihe, T):
    rho_t = [rho0]
    for t in range(T):
        rho_t.append(zeitschritt_rk4(rho_t[-1], H, gamma, g_vol_reihe[t])) # Jeder neue Zustand baut auf dem vorherigen auf
    return rho_t

# Physikalische Eigenschaften überprüfen
def pruefe_dichtematrix(rho, toleranz = 1e-8):
    spur_ok= abs(np.trace(rho)-1) < toleranz # Spur gleich 1
    hermitesch_ok = np.allclose(rho, rho.conj().T, atol=toleranz) # ρ = ρ†
    eigenwert_ok = np.all(np.linalg.eigvalsh(rho) >= -toleranz) # Keine negativen Eigenwerte, also positiv semidefinit
    return spur_ok and hermitesch_ok and eigenwert_ok

# Von-Neumann Entropie berechnen
def von_neumann_entropie(rho):
    try:
        eigenwerte = np.linalg.eigvalsh(rho)
    except np.linalg.LinAlgError: # Ausweichlösung, falls die Berechnung nicht konvergiert
        eigenwerte = np.linalg.eigvals(rho).real
    eigenwerte = np.clip(eigenwerte, 1e-12, None) # Verhindert log(0)
    eigenwerte = eigenwerte / eigenwerte.sum()
    return -np.sum(eigenwerte * np.log(eigenwerte)) # S(ρ) = -Σ λ log(λ)

# Berechnung des Hamiltonians zum Zeitpunkt t=0
def konstruiere_hamiltonian(renditen, regime, vol_t, mu_vol, sigma_vol):
    H = np.zeros((3, 3), dtype=complex)
    for i in range(3):
        tage = renditen[regime == i+1]
        H[i, i] = np.mean(tage) if len(tage) > 0 else 0.0 # Diagonale ist die mittlere Rendite im jeweiligen Regime
    for i, j in [(0,1), (0,2), (1,2)]:
        r_i = renditen[regime == i+1]
        r_j = renditen[regime == j+1]
        min_len = min(len(r_i), len(r_j)) # Beide Reihen werden auf die gleiche Länge gekürzt
        korr = np.corrcoef(r_i[:min_len], r_j[:min_len])[0,1] if min_len > 1 else 0.0
        H[i,j] = korr + 1j * schockstaerke(vol_t, mu_vol, sigma_vol) # Realteil aus der Korrelation, Imaginärteil aus der Schockstärke
        H[j,i] = H[i,j].conj() # Sorgt dafür, dass H hermitesch bleibt
    return H

# Verlustfunktion für Optimierung des Hamiltonians
def verlustfunktion(theta, rho_folge, gamma, g_vol_reihe):
    H = sum(theta[k] * lambda_basis()[k] for k in range(9))
    verlust = 0.0
    for t in range(len(rho_folge) - 1):
        rho_dot = (rho_folge[t+1] - rho_folge[t]) # Beobachtete Änderung von einem Tag zum nächsten
        L_ops = alle_lindblad_operatoren(gamma, rho_folge[t], g_vol_reihe[t])
        vorhersage = kohaerente_entwicklung(H, rho_folge[t]) + dissipator(rho_folge[t], L_ops) # Vom Modell vorhergesagte Änderung
        verlust += np.linalg.norm(rho_dot - vorhersage, 'fro')**2 # Quadrierter Frobenius-Abstand
    return verlust.real

# Basis aus 9 hermiteschen Matrizen für die Parametrisierung von H
def lambda_basis():
    L = [np.zeros((3,3), dtype=complex) for _ in range(9)]
    for i in range(3):
        L[i][i,i] = 1.0 # Drei Basismatrizen für die Diagonale
    for k, (i,j) in enumerate([(0,1),(0,2),(1,2)]):
        L[3+k][i,j] = 1.0 # Drei Basismatrizen für die Realteile außerhalb der Diagonale
        L[3+k][j,i] = 1.0
    for k, (i,j) in enumerate([(0,1),(0,2),(1,2)]):
        L[6+k][i,j] = -1j # Drei Basismatrizen für die Imaginärteile außerhalb der Diagonale
        L[6+k][j,i] =  1j
    return L

# Gradient der Verlustfunktion nach den 9 Parametern
def gradient(theta, rho_folge, gamma, g_vol_reihe):
    H = sum(theta[k] * lambda_basis()[k] for k in range(9))
    basis = lambda_basis()
    grad = np.zeros(9)
    for t in range(len(rho_folge) - 1):
        rho_dot = (rho_folge[t+1] - rho_folge[t])
        L_ops = alle_lindblad_operatoren(gamma, rho_folge[t], g_vol_reihe[t])
        residuum = rho_dot - kohaerente_entwicklung(H, rho_folge[t]) - dissipator(rho_folge[t], L_ops) # Was das Modell noch nicht erklärt
        for k in range(9):
            richtung = kohaerente_entwicklung(basis[k], rho_folge[t]) # Einfluss des k-ten Parameters auf die Vorhersage
            grad[k] += -2 * np.trace(residuum.conj().T @ richtung).real
    return grad

# Kalibrierung des Hamiltonians über Gradientenabstieg
def kalibriere_hamiltonian(rho_folge, gamma, g_vol_reihe, lernrate=0.001, schritte=500,
                            lmbda=0.01, max_grad_norm=10.0):
    theta = np.zeros(9)
    for _ in range(schritte):
        grad = gradient(theta, rho_folge, gamma, g_vol_reihe)
        grad_norm = np.linalg.norm(grad)
        if grad_norm > max_grad_norm: # Zu große Gradienten werden auf die Länge max_grad_norm gekürzt, die Richtung bleibt gleich
            grad = grad * (max_grad_norm / grad_norm)
        theta -= lernrate * (grad + 2 * lmbda * theta) # Schritt gegen den Gradienten, lmbda ist die ℓ2-Regularisierung
        if not np.all(np.isfinite(theta)) or np.max(np.abs(theta)) > 1e6: # Abbruch, falls die Parameter trotzdem divergieren
            theta = np.nan_to_num(theta, nan=0.0, posinf=1e6, neginf=-1e6)
            break
    return sum(theta[k] * lambda_basis()[k] for k in range(9)) # Zusammensetzen von H aus Parametern und Basis

if __name__ == "__main__":
    # Selbsttest, wird nur ausgeführt, wenn modell.py direkt gestartet wird
    # und nicht, wenn eine andere Datei es importiert
    rho_folge = simuliere(initialisiere_dichtematrix(0.3, 0.4, 0.3), np.eye(3),
                initialisiere_gamma(np.array([[0,300,50],[200,0,150],[50,100,0]])), [1.0]*20, 20)
    H_opt = kalibriere_hamiltonian(rho_folge, initialisiere_gamma(
                np.array([[0,300,50],[200,0,150],[50,100,0]])), [1.0]*20)
    print("Selbsttest modell.py, H_opt hermitesch:", np.allclose(H_opt, H_opt.conj().T))