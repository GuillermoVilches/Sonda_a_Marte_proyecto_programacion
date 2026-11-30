"""
Sonda_marte.py
Lógica numérica modular para los 6 apartados del proyecto.
Conecta las implementaciones propias de MY_FUNCIONES.py, valida con NumPy
y lanza el dashboard interactivo de gui_sonda_marte.py.
"""

import numpy as np

from MY_FUNCIONES import (
    lu,
    my_regresion_lineal,
    my_trapecio_acumulado,
    my_simpson_datos,
    my_interpolacion_1D_vec,
    my_diferencias_finitas,
    my_newton_raphson,
)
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
# FUNCIONES DE CÁLCULO NUMÉRICO (APARTADOS 1 A 6)
# ---------------------------------------------------------------------------

def resolver_balance_masas():
    """Apartado 1: Resuelve A x = b con factorización PA = LU y valida con NumPy."""
    A_mat = np.array([
        [1.0,  1.0,  1.0],
        [1.0,  1.0, -1.0],
        [1.0, -2.0,  0.0],
    ], dtype=float)
    b_vec = np.array([50000.0, 15000.0, 0.0], dtype=float)

    masas = lu(A_mat, b_vec)
    masas_ref = np.linalg.solve(A_mat, b_vec)
    assert np.max(np.abs(masas - masas_ref)) < 1e-8

    cond_A = float(np.linalg.cond(A_mat))
    return masas, cond_A


def calibrar_sensor(V, P):
    """Apartado 2: Ajusta P(V) = theta_1 * V + theta_0 por mínimos cuadrados."""
    theta_0, theta_1 = my_regresion_lineal(V, P)
    theta_1_ref, theta_0_ref = np.polyfit(V, P, 1)
    assert abs(theta_1 - theta_1_ref) < 1e-8
    assert abs(theta_0 - theta_0_ref) < 1e-8
    return float(theta_1), float(theta_0)


def calcular_altitud(t, v):
    """Apartado 3: Integración acumulada vectorizada por trapecios."""
    return my_trapecio_acumulado(t, v)


def calcular_altitud_simpson(t, v):
    """Apartado 3 (comprobación): Integración total por regla de Simpson 1/3."""
    return float(my_simpson_datos(t, v))


def estimar_densidad(h, alt_tab, dens_tab):
    """Apartado 4: Interpolación lineal 1D vectorizada sobre la tabla discreta."""
    return my_interpolacion_1D_vec(alt_tab, dens_tab, h)


def calcular_aceleracion(t, v):
    """Apartado 5: Derivada numérica por diferencias finitas de 2.º orden."""
    a = my_diferencias_finitas(t, v)
    a_ref = np.gradient(v, t, edge_order=2)
    assert np.max(np.abs(a - a_ref)) < 1e-8
    return a


def velocidad_teorica(t):
    """Función continua v(t)."""
    return 2500.0 / (1.0 + np.exp(-0.05 * (t - 60.0))) - 118.0


def derivada_velocidad(t):
    """Derivada analítica dv/dt."""
    s = 1.0 / (1.0 + np.exp(-0.05 * (t - 60.0)))
    return 125.0 * s * (1.0 - s)


def encontrar_tiempo_critico(v_target=340.0, t0=60.0, tol=1e-8, max_iter=50):
    """Apartado 6: Raíz de v(t) - v_target = 0 mediante Newton-Raphson."""
    f = lambda t: velocidad_teorica(t) - v_target
    t_raiz, iteraciones = my_newton_raphson(
        f, derivada_velocidad, x0=t0, tol=tol, max_iter=max_iter
    )
    return float(t_raiz), iteraciones


def ejecutar_calculos():
    """Ejecuta todos los apartados numéricos y devuelve un diccionario de resultados."""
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