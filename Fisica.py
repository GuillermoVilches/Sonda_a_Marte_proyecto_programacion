import numpy as np

# Importación de datos de telemetría y funciones numéricas desde Sonda_marte.py
from Sonda_marte import (
    V_sensor,                  # Voltaje medido por el transductor del tubo Pitot [V]
    P_sensor,                  # Presión dinámica de calibración en laboratorio [kPa]
    altitudes_tab,             # Altitudes discretas del modelo atmosférico ISA [m]
    densidades_tab,            # Densidad del aire correspondiente a cada altitud [kg/m^3]
    t_vuelo,                   # Vector de tiempo de telemetría de ascenso a 1 Hz [s]
    v_vuelo,                   # Perfil temporal de velocidad axial del lanzador [m/s]
    resolver_balance_masas,    # Función que obtiene el reparto de propelente entre 3 tanques [kg]
    calibrar_sensor,           # Función que obtiene la curva lineal de calibración del tubo Pitot [kPa/V, kPa]
    calcular_altitud,          # Función que integra v(t) para reconstruir la altitud h(t) [m]
    calcular_altitud_simpson,  # Función que verifica la altitud final mediante regla de Simpson [m]
    estimar_densidad,          # Función que estima la densidad atmosférica rho(t) a lo largo del ascenso [kg/m^3]
    calcular_aceleracion,      # Función que deriva v(t) para obtener la aceleración axial a(t) [m/s^2]
    velocidad_teorica,         # Modelo físico continuo de la velocidad del vehículo v(t) [m/s]
    derivada_velocidad,        # Tasa instantánea analítica de cambio de velocidad dv/dt [m/s^2]
    encontrar_tiempo_critico,  # Función que halla el instante en que se alcanza una velocidad objetivo [s]
)

G_ESTANDAR = 9.80665           # Aceleración gravitatoria estándar terrestre para expresar cargas en 'g' [m/s^2]
LINEA_KARMAN = 100000.0        # Frontera convencional entre la atmósfera terrestre y el espacio exterior [m]
VELOCIDAD_SONIDO = 340.0       # Velocidad aproximada del sonido en aire estándar (Mach 1) [m/s]


# ---------------------------------------------------------------------------
# APARTADO 1: BALANCE DE MASAS DE PROPELENTE
# ---------------------------------------------------------------------------

masas, cond_A = resolver_balance_masas()
m1, m2, m3 = masas
masa_total = float(np.sum(masas))
# Significado físico: m1 (21 666.67 kg), m2 (10 833.33 kg) y m3 (17 500.00 kg) son las masas de
# propelente asignadas a cada depósito de la primera etapa del lanzador Ares-I para mantener el
# centro de masas dentro de los márgenes de estabilidad aerodinámica y los requisitos de flujo másico.
# Validación de orden de magnitud: cada tanque almacena del orden de 10^4 kg y la suma exacta es
# 50 000 kg (50 t), coherente con la primera etapa de un lanzador orbital pesado hacia Marte.
# Condicionamiento: cond(A) ~ 3.85 (orden 10^0), lo que indica un sistema muy bien condicionado donde
# pequeñas incertidumbres en los datos de masa no se amplifican en la solución.


# ---------------------------------------------------------------------------
# APARTADO 2: CALIBRACIÓN DEL SENSOR DE PRESIÓN DINÁMICA (TUBO PITOT)
# ---------------------------------------------------------------------------

theta_1, theta_0 = calibrar_sensor(V_sensor, P_sensor)
theta_1_si = theta_1 * 1e3     # Sensibilidad convertida a unidades básicas SI [Pa/V]
theta_0_si = theta_0 * 1e3     # Offset de cero convertido a unidades básicas SI [Pa]
# Significado físico: theta_1 (~21.11 kPa/V = 2.11e4 Pa/V) es la sensibilidad del transductor de
# presión dinámica (cuántos pascales aumenta la presión medida por cada voltio de señal eléctrica),
# mientras que theta_0 (~-0.28 kPa = -278 Pa) es el sesgo o error sistemático a voltaje nulo.
# Validación de orden de magnitud: la pendiente es del orden de 10^4 Pa/V y el offset es dos órdenes
# de magnitud inferior al rango de trabajo (10^5 Pa), confirmando una respuesta lineal fiable del Pitot.


# ---------------------------------------------------------------------------
# APARTADO 3: RECONSTRUCCIÓN DE LA TRAYECTORIA VERTICAL h(t)
# ---------------------------------------------------------------------------

h_vuelo = calcular_altitud(t_vuelo, v_vuelo)
h_final_m = float(h_vuelo[-1])
h_final_km = h_final_m / 1000.0
h_simpson_m = calcular_altitud_simpson(t_vuelo, v_vuelo)
dif_integracion_m = abs(h_final_m - h_simpson_m)
t_karman = float(t_vuelo[np.argmax(h_vuelo >= LINEA_KARMAN)])
# Significado físico: h(t) reconstruye la altitud del lanzador integrando la velocidad sin depender
# de seguimiento por radar externo; h(120 s) ~ 135 840 m (135.84 km) es la cota alcanzada a los 2 minutos.
# Validación de orden de magnitud: altitud del orden de 10^5 m que supera la línea de Kármán (100 km)
# hacia t ~ 104 s, confirmando la salida de la atmósfera densa antes del fin de la fase analizada.
# Consistencia numérica: la diferencia entre trapecios y Simpson es despreciable frente a 10^5 m.


# ---------------------------------------------------------------------------
# APARTADO 4: ESTIMACIÓN DE LA DENSIDAD ATMOSFÉRICA rho(t)
# ---------------------------------------------------------------------------

rho_vuelo = estimar_densidad(h_vuelo, altitudes_tab, densidades_tab)
rho_inicial = float(rho_vuelo[0])
rho_final = float(rho_vuelo[-1])
t_limite_tabla = float(t_vuelo[np.argmax(h_vuelo >= altitudes_tab[-1])])
# Significado físico: rho(t) representa la densidad del aire que rodea al cohete en cada instante,
# factor clave que gobierna la presión dinámica q = 0.5 * rho * v^2 y la resistencia aerodinámica.
# Validación de orden de magnitud: parte de 1.225 kg/m^3 (orden 10^0, valor exacto de la atmósfera
# estándar ISA a nivel del mar) y cae dos órdenes de magnitud hasta 0.018 kg/m^3 (orden 10^-2) al
# superar los 30 000 m (hacia t ~ 65 s), donde satura por alcanzar el límite superior de la tabla ISA.


# ---------------------------------------------------------------------------
# APARTADO 5: ACELERACIÓN AXIAL Y CARGA ESTRUCTURAL a(t)
# ---------------------------------------------------------------------------

a_vuelo = calcular_aceleracion(t_vuelo, v_vuelo)
idx_amax = int(np.argmax(a_vuelo))
a_max = float(a_vuelo[idx_amax])
a_max_g = a_max / G_ESTANDAR
t_amax = float(t_vuelo[idx_amax])
# Significado físico: a(t) = dv/dt cuantifica la aceleración axial y, por tanto, el factor de carga
# inercial que soportan el fuselaje, los anclajes y la instrumentación científica de la sonda.
# Validación de orden de magnitud: el pico alcanza ~31.24 m/s^2 (~3.19 g, orden 10^1 m/s^2) en
# t = 60 s, situándose por debajo del límite estructural habitual (~4 g) para cargas espaciales.


# ---------------------------------------------------------------------------
# APARTADO 6: INSTANTE CRÍTICO DE TRANSICIÓN A RÉGIMEN SUPERSÓNICO
# ---------------------------------------------------------------------------

# Justificación del punto inicial t0 = 60.0 s para Newton-Raphson:
# En el modelo logístico v(t), t = 60.0 s es el punto de inflexión exacto de la curva, donde la
# derivada v'(t) alcanza su máximo global (31.25 m/s^2) y equidista de los extremos de [0, 120] s.
# Elegir t0 = 60.0 s evita las colas asintóticas planas (t cercano a 0 s o 120 s), donde v'(t) -> 0
# provocaría divisiones por valores muy pequeños y saltos fuera de dominio, garantizando convergencia
# cuadrática rápida y estable para cualquier velocidad objetivo del rango del slider (300-1000 m/s).
t_crit, iters_crit = encontrar_tiempo_critico(v_target=VELOCIDAD_SONIDO, t0=60.0)
a_en_tcrit = float(derivada_velocidad(t_crit))
# Significado físico: t_crit (~30.10 s) es el instante exacto en que el lanzador alcanza 340 m/s
# (Mach 1 aproximado), cruzando la barrera del sonido y entrando en régimen supersónico, zona crítica
# por la aparición de ondas de choque y aumento de vibraciones aerodinámicas.
# Validación de orden de magnitud: ocurre en el orden de 10^1 s (durante el primer minuto de vuelo),
# coherente con un ascenso orbital real antes del pico de aceleración en t = 60 s.


if __name__ == "__main__":
    print("=== INFORME FÍSICO EN UNIDADES SI (MISIÓN SONDA A MARTE - ARES-I) ===")
    print(f"[1] Balance de masas       : m1 = {m1:.2f} kg | m2 = {m2:.2f} kg | m3 = {m3:.2f} kg "
          f"(Total = {masa_total:.2f} kg, cond(A) = {cond_A:.2f})")
    print(f"[2] Calibración tubo Pitot : theta_1 = {theta_1:.4f} kPa/V ({theta_1_si:.1f} Pa/V) | "
          f"theta_0 = {theta_0:.4f} kPa ({theta_0_si:.1f} Pa)")
    print(f"[3] Altitud reconstruida   : h(120 s) = {h_final_m:.2f} m ({h_final_km:.2f} km) | "
          f"Simpson = {h_simpson_m:.2f} m (dif = {dif_integracion_m:.2e} m) | "
          f"Kármán (100 km) en t ~ {t_karman:.0f} s")
    print(f"[4] Densidad atmosférica   : rho(0 s) = {rho_inicial:.3f} kg/m^3 | "
          f"rho(120 s) = {rho_final:.3f} kg/m^3 (satura > 30 km en t ~ {t_limite_tabla:.0f} s)")
    print(f"[5] Aceleración máxima     : a_max = {a_max:.2f} m/s^2 ({a_max_g:.2f} g) en t = {t_amax:.0f} s")
    print(f"[6] Instante Mach 1        : v_target = {VELOCIDAD_SONIDO:.1f} m/s -> "
          f"t_crit = {t_crit:.4f} s ({iters_crit} iter., t0 = 60.0 s, a(t_crit) = {a_en_tcrit:.2f} m/s^2)")