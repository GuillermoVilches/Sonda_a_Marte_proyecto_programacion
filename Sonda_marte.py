"""
Sonda_marte.py
Cálculos numéricos de los 6 apartados usando NumPy de forma sencilla y vectorizada,
y lanzamiento de la interfaz gráfica interactiva (gui_sonda_marte.py).
"""

import numpy as np
from gui_sonda_marte import lanzar_dashboard


# ---------------------------------------------------------------------------
# DATOS DE ENTRADA
# ---------------------------------------------------------------------------

V_sensor = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8], dtype=float)
P_sensor = np.array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3], dtype=float)

altitudes_tab = np.array([0, 5000, 10000, 15000, 20000, 25000, 30000], dtype=float)
densidades_tab = np.array([1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018], dtype=float)

t_vuelo = np.linspace(0.0, 120.0, 121)
v_vuelo = 2500.0 / (1.0 + np.exp(-0.05 * (t_vuelo - 60.0))) - 118.0


# ---------------------------------------------------------------------------
# FUNCIONES DE CÁLCULO NUMÉRICO CON NUMPY (APARTADOS 1 A 6)
# ---------------------------------------------------------------------------

def resolver_balance_masas():
    """Apartado 1: Resuelve A x = b con np.linalg.solve."""
    A_mat = np.array([
        [1.0,  1.0,  1.0],
        [1.0,  1.0, -1.0],
        [1.0, -2.0,  0.0],
    ], dtype=float)
    b_vec = np.array([50000.0, 15000.0, 0.0], dtype=float)

    masas = np.linalg.solve(A_mat, b_vec)
    cond_A = float(np.linalg.cond(A_mat))
    return masas, cond_A


def calibrar_sensor(V, P):
    """Apartado 2: Regresión lineal P(V) = theta_1 * V + theta_0 con np.polyfit."""
    theta_1, theta_0 = np.polyfit(V, P, 1)
    return float(theta_1), float(theta_0)


def calcular_altitud(t, v):
    """Apartado 3: Integración acumulada h(t) por trapecios vectorizados con NumPy."""
    dt = np.diff(t)
    areas = 0.5 * (v[:-1] + v[1:]) * dt
    return np.concatenate(([0.0], np.cumsum(areas)))


def calcular_altitud_simpson(t, v):
    """Apartado 3: Altitud final por Simpson 1/3 compuesto vectorizado con NumPy."""
    h = t[1] - t[0]
    return float((h / 3.0) * (
        v[0] + 4.0 * np.sum(v[1:-1:2]) + 2.0 * np.sum(v[2:-2:2]) + v[-1]
    ))


def estimar_densidad(h, alt_tab, dens_tab):
    """Apartado 4: Interpolación lineal 1D de rho(t) con np.interp."""
    return np.interp(h, alt_tab, dens_tab)


def calcular_aceleracion(t, v):
    """Apartado 5: Derivada numérica a(t) = dv/dt de 2.º orden con np.gradient."""
    return np.gradient(v, t, edge_order=2)


def velocidad_teorica(t):
    """Modelo continuo de velocidad v(t) [m/s]."""
    return 2500.0 / (1.0 + np.exp(-0.05 * (t - 60.0))) - 118.0


def derivada_velocidad(t):
    """Derivada analítica dv/dt [m/s^2]."""
    s = 1.0 / (1.0 + np.exp(-0.05 * (t - 60.0)))
    return 125.0 * s * (1.0 - s)


def encontrar_tiempo_critico(v_target=340.0, t0=60.0, tol=1e-8, max_iter=50):
    """Apartado 6: Raíz de v(t) - v_target = 0 mediante Newton-Raphson."""
    t = float(t0)
    for iteracion in range(1, max_iter + 1):
        f_val = velocidad_teorica(t) - v_target
        df_val = derivada_velocidad(t)
        if abs(df_val) < 1e-12:
            raise ValueError("Derivada casi nula en Newton-Raphson.")
        t_nuevo = t - f_val / df_val
        if abs(t_nuevo - t) < tol:
            return float(t_nuevo), iteracion
        t = t_nuevo
    raise RuntimeError("Newton-Raphson no convergió.")


def ejecutar_calculos():
    """Ejecuta los 6 apartados y devuelve un diccionario con los resultados."""
    masas, cond_A = resolver_balance_masas()
    theta_1, theta_0 = calibrar_sensor(V_sensor, P_sensor)
    h_vuelo = calcular_altitud(t_vuelo, v_vuelo)
    h_simpson = calcular_altitud_simpson(t_vuelo, v_vuelo)
    rho_vuelo = estimar_densidad(h_vuelo, altitudes_tab, densidades_tab)
    a_vuelo = calcular_aceleracion(t_vuelo, v_vuelo)
    t_crit, iters_crit = encontrar_tiempo_critico(v_target=340.0, t0=60.0)

    return {
        "masas": masas,
        "cond_A": cond_A,
        "theta_1": theta_1,
        "theta_0": theta_0,
        "h_vuelo": h_vuelo,
        "h_simpson": h_simpson,
        "rho_vuelo": rho_vuelo,
        "a_vuelo": a_vuelo,
        "t_crit": t_crit,
        "iters_crit": iters_crit,
    }


if __name__ == "__main__":
    res = ejecutar_calculos()

    lanzar_dashboard(
        V_sensor=V_sensor,
        P_sensor=P_sensor,
        t_vuelo=t_vuelo,
        masas=res["masas"],
        cond_A=res["cond_A"],
        theta_1=res["theta_1"],
        theta_0=res["theta_0"],
        h_vuelo=res["h_vuelo"],
        rho_vuelo=res["rho_vuelo"],
        a_vuelo=res["a_vuelo"],
        velocidad_teorica=velocidad_teorica,
        encontrar_tiempo_critico=encontrar_tiempo_critico,
    )