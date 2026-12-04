import math
import numpy as np
import MY_FUNCIONES as mf

# =============================================================================
# DATOS DEL ENUNCIADO (MISIÓN SONDA A MARTE - LANZADOR ARES-I)
# =============================================================================
G_GRAVEDAD = 9.81  # [m/s^2]

# 1. Balance de masas de los 3 tanques de propelente [kg]
A_MASAS = [
    [1.0,  1.0,  1.0],
    [1.0,  1.0, -1.0],
    [1.0, -2.0,  0.0],
]
B_MASAS = [50000.0, 15000.0, 0.0]

# 2. Calibración del tubo Pitot: Voltaje [V] y Presión dinámica [kPa]
V_SENSOR = [0.5, 1.2, 2.3, 3.1, 4.0, 4.8]
P_SENSOR = [10.1, 25.5, 48.0, 65.2, 83.9, 101.3]

# 3 y 4. Tabla atmosférica simplificada: Altitud [m] y Densidad [kg/m^3]
ALTITUDES_TAB = [0.0, 5000.0, 10000.0, 15000.0, 20000.0, 25000.0, 30000.0]
DENSIDADES_TAB = [1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018]


# =============================================================================
# MODELO DE VELOCIDAD DEL ENUNCIADO (APARTADOS 3, 5 Y 6)
# =============================================================================
def velocidad_teorica(t):
    """Modelo continuo de velocidad v(t) [m/s]."""
    return 2500.0 / (1.0 + math.exp(-0.05 * (t - 60.0))) - 118.0


def derivada_velocidad(t):
    """Derivada analítica v'(t) [m/s^2] para MY_newton_raphson."""
    sigmoide = 1.0 / (1.0 + math.exp(-0.05 * (t - 60.0)))
    return 2500.0 * 0.05 * sigmoide * (1.0 - sigmoide)


def calcular_tiempo_critico_MY(v_target=340.0):
    """Resuelve v(t) = v_target con nuestra función MY_newton_raphson (t0 = 60 s)."""
    def funcion_error(t):
        return velocidad_teorica(t) - v_target

    return mf.MY_newton_raphson(funcion_error, derivada_velocidad, x0=60.0)


def calcular_tiempo_critico_normal(v_target=340.0):
    """Resuelve v(t) = v_target de la manera normal (despeje analítico con NumPy)."""
    return float(60.0 - 20.0 * np.log(2500.0 / (v_target + 118.0) - 1.0))


def _integrar_numpy(t, v):
    """Integral acumulada con la función de trapecio de NumPy."""
    trapz_np = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return np.array([0.0] + [float(trapz_np(v[:i + 1], t[:i + 1])) for i in range(1, len(t))])


# =============================================================================
# LLAMADAS PARA RESOLVER LA SONDA (VÍA PROPIA MY_FUNCIONES + VÍA NORMAL NUMPY)
# =============================================================================
def ejecutar_analisis_mision():
    """Resuelve los 6 apartados tanto con MY_FUNCIONES como de la manera normal (NumPy)."""
    # Vectores de telemetría (1 Hz durante 120 s)
    t_my = mf.MY_linspace(0.0, 120.0, 121)
    v_my = [velocidad_teorica(ti) for ti in t_my]
    t_np = np.linspace(0.0, 120.0, 121)
    v_np = 2500.0 / (1.0 + np.exp(-0.05 * (t_np - 60.0))) - 118.0

    # --- A) RESOLUCIÓN CON NUESTRAS FUNCIONES (MY_FUNCIONES) ---
    masas_my = mf.MY_gauss(A_MASAS, B_MASAS)
    pend_my, ord_my, p_fit_my, r2_my = mf.MY_regresion_lineal(V_SENSOR, P_SENSOR)
    h_my = mf.MY_trapecio_acumulado(t_my, v_my)
    rho_my = mf.MY_interpolacion_lineal(h_my, ALTITUDES_TAB, DENSIDADES_TAB)
    a_my = mf.MY_derivacion_finitas(t_my, v_my)
    t_crit_my, iters_my = calcular_tiempo_critico_MY(340.0)

    # --- B) RESOLUCIÓN DE LA MANERA NORMAL (NUMPY) ---
    masas_np = np.linalg.solve(A_MASAS, B_MASAS)
    pend_np, ord_np = np.polyfit(V_SENSOR, P_SENSOR, 1)
    p_fit_np = pend_np * np.array(V_SENSOR) + ord_np
    h_np = _integrar_numpy(t_np, v_np)
    rho_np = np.interp(h_np, ALTITUDES_TAB, DENSIDADES_TAB)
    a_np = np.gradient(v_np, t_np)
    t_crit_np = calcular_tiempo_critico_normal(340.0)

    return {
        # Datos comunes
        "V_sensor": V_SENSOR,
        "P_sensor": P_SENSOR,
        "altitudes_tab": ALTITUDES_TAB,
        "densidades_tab": DENSIDADES_TAB,
        "g": G_GRAVEDAD,
        "velocidad_teorica": velocidad_teorica,
        # Resultados MY_FUNCIONES
        "t_my": t_my,
        "v_my": v_my,
        "masas_my": masas_my,
        "pend_my": pend_my,
        "ord_my": ord_my,
        "p_fit_my": p_fit_my,
        "r2_my": r2_my,
        "h_my": h_my,
        "rho_my": rho_my,
        "a_my": a_my,
        "t_crit_my": t_crit_my,
        "iters_my": iters_my,
        "calcular_t_crit_MY": calcular_tiempo_critico_MY,
        # Resultados manera normal (NumPy)
        "t_np": t_np,
        "v_np": v_np,
        "masas_np": masas_np,
        "pend_np": float(pend_np),
        "ord_np": float(ord_np),
        "p_fit_np": p_fit_np,
        "h_np": h_np,
        "rho_np": rho_np,
        "a_np": a_np,
        "t_crit_np": t_crit_np,
        "calcular_t_crit_normal": calcular_tiempo_critico_normal,
    }