"""
Fisica.py
Análisis físico, criterios de precisión numérica, número de iteraciones, unidades en el
Sistema Internacional (SI) y justificación de los métodos óptimos empleados en Sonda_marte.py.
"""

import numpy as np

from MY_FUNCIONES import my_secante, my_biseccion
from Sonda_marte import (
    V_sensor,                  # Voltaje medido por el transductor del tubo Pitot [V]
    P_sensor,                  # Presión dinámica de calibración en laboratorio [kPa]
    altitudes_tab,             # Altitudes discretas del modelo atmosférico ISA [m]
    densidades_tab,            # Densidad del aire correspondiente a cada altitud [kg/m^3]
    t_vuelo,                   # Vector de tiempo de telemetría de ascenso a 1 Hz [s]
    v_vuelo,                   # Perfil temporal de velocidad axial del lanzador [m/s]
    resolver_balance_masas,    # Apartado 1: Reparto de propelente entre 3 tanques [kg]
    calibrar_sensor,           # Apartado 2: Curva lineal de calibración del Pitot [kPa/V, kPa]
    calcular_altitud,          # Apartado 3: Integración acumulada v(t) -> h(t) [m]
    calcular_altitud_simpson,  # Apartado 3: Verificación de altitud final con Simpson 1/3 [m]
    estimar_densidad,          # Apartado 4: Densidad atmosférica rho(t) interpolada [kg/m^3]
    calcular_aceleracion,      # Apartado 5: Aceleración axial a(t) por diferencias finitas [m/s^2]
    velocidad_teorica,         # Modelo físico continuo de velocidad v(t) [m/s]
    derivada_velocidad,        # Derivada analítica exacta dv/dt [m/s^2]
    encontrar_tiempo_critico,  # Apartado 6: Instante crítico v(t) = v_target [s]
)

# ---------------------------------------------------------------------------
# CONSTANTES FÍSICAS Y CRITERIOS GLOBALES DE PRECISIÓN
# ---------------------------------------------------------------------------

G_ESTANDAR = 9.80665           # Aceleración gravitatoria estándar terrestre [m/s^2]
LINEA_KARMAN = 100000.0        # Frontera convencional atmósfera-espacio [m]
VELOCIDAD_SONIDO = 340.0       # Velocidad aproximada del sonido en aire estándar (Mach 1) [m/s]

TOL_RAICES = 1e-8              # Tolerancia de parada |x_{k+1} - x_k| < 1e-8 s (precisión sub-nanosegundo)
TOL_PIVOTE = 1e-12             # Umbral de seguridad frente a pivotes/derivadas nulas
MAX_ITER_NR = 50               # Límite de iteraciones para Newton-Raphson
MAX_ITER_ABIERTO = 100         # Límite de iteraciones para Secante y Bisección


# ---------------------------------------------------------------------------
# APARTADO 1: BALANCE DE MASAS DE PROPELENTE (MÉTODO ÓPTIMO: FACTORIZACIÓN PA = LU)
# ---------------------------------------------------------------------------

masas, cond_A = resolver_balance_masas()
m1, m2, m3 = masas
masa_total = float(np.sum(masas))
# Justificación del método: PA = LU es un método directo con error solo de redondeo máquina
# (~1e-16), sin depender de tolerancias ni iteraciones como Jacobi o Gauss-Seidel (que además
# no tienen garantizada la convergencia sin reordenar al no ser A diagonalmente dominante).
# Unidades SI: masas en kilogramos [kg]; cond(A) ~ 3.85 adimensional (bien condicionado).


# ---------------------------------------------------------------------------
# APARTADO 2: CALIBRACIÓN DEL TUBO PITOT (MÉTODO ÓPTIMO: MÍNIMOS CUADRADOS LINEALES)
# ---------------------------------------------------------------------------

theta_1, theta_0 = calibrar_sensor(V_sensor, P_sensor)
theta_1_si = theta_1 * 1e3     # Sensibilidad en unidades básicas SI [Pa/V]
theta_0_si = theta_0 * 1e3     # Offset en unidades básicas SI [Pa]
# Justificación del método: Minimiza el residuo cuadrático frente al ruido experimental de
# calibración, mientras que la interpolación polinómica exacta forzaría oscilaciones espurias.
# Unidades SI: voltaje V [V], presión P [kPa] = 10^3 [Pa], pendiente theta_1 [Pa/V], offset [Pa].


# ---------------------------------------------------------------------------
# APARTADO 3: TRAYECTORIA VERTICAL h(t) (TRAPECIO ACUMULADO + SIMPSON 1/3)
# ---------------------------------------------------------------------------

h_vuelo = calcular_altitud(t_vuelo, v_vuelo)
h_final_m = float(h_vuelo[-1])
h_final_km = h_final_m / 1000.0
h_simpson_m = calcular_altitud_simpson(t_vuelo, v_vuelo)
dif_integracion_m = abs(h_final_m - h_simpson_m)
t_karman = float(t_vuelo[np.argmax(h_vuelo >= LINEA_KARMAN)])
# Criterio de precisión y método: Con paso temporal uniforme dt = 1.0 s (N = 120 subintervalos
# pares), Simpson 1/3 posee error de truncamiento O(dt^4) frente a O(dt^2) del trapecio;
# ambos coinciden hasta la centésima de metro (~0.02 m sobre 135 840 m, error relativo ~1.5e-7).
# Unidades SI: tiempo t [s], velocidad v [m/s], altitud h [m] (equivalente en [km]).


# ---------------------------------------------------------------------------
# APARTADO 4: DENSIDAD ATMOSFÉRICA rho(t) (INTERPOLACIÓN LINEAL 1D VECTORIZADA)
# ---------------------------------------------------------------------------

rho_vuelo = estimar_densidad(h_vuelo, altitudes_tab, densidades_tab)
rho_inicial = float(rho_vuelo[0])
rho_final = float(rho_vuelo[-1])
t_limite_tabla = float(t_vuelo[np.argmax(h_vuelo >= altitudes_tab[-1])])
# Justificación del método: Preserva la monotonía decreciente y positividad física de rho(h)
# y satura de forma segura por encima de 30 000 m, evitando oscilaciones de Runge de grado 6.
# Unidades SI: altitud h [m], densidad atmosférica rho [kg/m^3].


# ---------------------------------------------------------------------------
# APARTADO 5: ACELERACIÓN AXIAL a(t) (DIFERENCIAS FINITAS DE 3 PUNTOS, ORDEN O(h^2))
# ---------------------------------------------------------------------------

a_vuelo = calcular_aceleracion(t_vuelo, v_vuelo)
idx_amax = int(np.argmax(a_vuelo))
a_max = float(a_vuelo[idx_amax])
a_max_g = a_max / G_ESTANDAR
t_amax = float(t_vuelo[idx_amax])
# Criterio de precisión y método: Esquema de 3 puntos centrado O(dt^2) en nodos interiores,
# 3 puntos adelantada O(dt^2) en t = 0 s y 3 puntos atrasada O(dt^2) en t = 120 s.
# Mantiene precisión de segundo orden en los bordes sin perder muestras de telemetría.
# Unidades SI: aceleración axial a [m/s^2] y factor de carga adimensional [g] (1 g = 9.80665 m/s^2).


# ---------------------------------------------------------------------------
# APARTADO 6: TRANSICIÓN SUPERSÓNICA (COMPARATIVA DE ITERACIONES Y PRECISIÓN)
# ---------------------------------------------------------------------------

# Justificación del punto inicial t0 = 60.0 s para Newton-Raphson:
# En v(t), t = 60.0 s es el punto de inflexión exacto donde v'(t) alcanza su máximo global
# (31.25 m/s^2) y equidista de [0, 120] s, evitando las colas planas donde v'(t) -> 0.
f_mach1 = lambda t: velocidad_teorica(t) - VELOCIDAD_SONIDO

t_crit, iters_nr = encontrar_tiempo_critico(
    v_target=VELOCIDAD_SONIDO, t0=60.0, tol=TOL_RAICES, max_iter=MAX_ITER_NR
)
t_sec, iters_sec = my_secante(
    f_mach1, x0=25.0, x1=35.0, tol=TOL_RAICES, max_iter=MAX_ITER_ABIERTO
)
t_bis, iters_bis = my_biseccion(
    f_mach1, a=0.0, b=120.0, tol=TOL_RAICES, max_iter=MAX_ITER_ABIERTO
)
a_en_tcrit = float(derivada_velocidad(t_crit))
# Comparativa de eficacia (para tol = 1e-8 s):
# - Newton-Raphson (elegido en Sonda_marte.py): convergencia cuadrática -> 6 iteraciones.
# - Secante (sin derivada analítica): convergencia superlineal (p ~ 1.618) -> 6 iteraciones.
# - Bisección en [0, 120] s: convergencia lineal O(2^-k) -> 34 iteraciones.
# Unidades SI: tiempo crítico t_crit [s], velocidad objetivo [m/s], aceleración [m/s^2].


if __name__ == "__main__":
    print("=== INFORME FÍSICO, PRECISIÓN, ITERACIONES Y UNIDADES SI (ARES-I) ===")
    print(f"Criterio global de tolerancia en raíces : tol = {TOL_RAICES:.1e} s\n")

    print(f"[1] Balance de masas (PA = LU)   : m1 = {m1:.2f} kg | m2 = {m2:.2f} kg | m3 = {m3:.2f} kg "
          f"(Total = {masa_total:.2f} kg, cond(A) = {cond_A:.2f})")
    print(f"[2] Calibración Pitot (Mín. Cuad): theta_1 = {theta_1:.4f} kPa/V ({theta_1_si:.1f} Pa/V) | "
          f"theta_0 = {theta_0:.4f} kPa ({theta_0_si:.1f} Pa)")
    print(f"[3] Altitud (Trapecio / Simpson) : h_trap(120 s) = {h_final_m:.2f} m ({h_final_km:.2f} km) | "
          f"h_simp(120 s) = {h_simpson_m:.2f} m (dif = {dif_integracion_m:.2e} m) | "
          f"Kármán en t ~ {t_karman:.0f} s")
    print(f"[4] Densidad atmosférica (1D)    : rho(0 s) = {rho_inicial:.3f} kg/m^3 | "
          f"rho(120 s) = {rho_final:.3f} kg/m^3 (satura > 30 000 m en t ~ {t_limite_tabla:.0f} s)")
    print(f"[5] Aceleración (3 pts O(h^2))   : a_max = {a_max:.2f} m/s^2 ({a_max_g:.2f} g) en t = {t_amax:.0f} s")
    print(f"[6] Instante Mach 1 ({VELOCIDAD_SONIDO:.0f} m/s)  : t_crit = {t_crit:.6f} s | a(t_crit) = {a_en_tcrit:.2f} m/s^2")
    print(f"    -> Iteraciones (tol = {TOL_RAICES:.0e}): Newton-Raphson = {iters_nr} iter | "
          f"Secante = {iters_sec} iter | Bisección = {iters_bis} iter")