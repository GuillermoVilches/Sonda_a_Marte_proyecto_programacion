"""
verificar_funciones.py
Comprueba que las funciones propias de MY_FUNCIONES.py dan exactamente los mismos
resultados que los cálculos con NumPy de Sonda_marte.py y las soluciones analíticas.
"""

import numpy as np

import Sonda_marte as sm
from MY_FUNCIONES import (
    gauss,
    lu,
    jacobi,
    gauss_seidel,
    my_regresion_lineal,
    my_interpolacion_polinomica,
    my_interpolacion_lagrange,
    my_interpolacion_1D,
    my_interpolacion_1D_vec,
    my_integracion_numerica,
    my_trapecio_acumulado,
    my_simpson_datos,
    my_derivada_3puntos_adelantada,
    my_derivada_3puntos_centrada,
    my_derivada_3puntos_atrasada,
    my_diferencias_finitas,
    my_newton_raphson,
    my_secante,
    my_biseccion,
)


def ejecutar_verificaciones():
    tol = 1e-7
    res = sm.ejecutar_calculos()

    # 1. Comparación directa con los 6 apartados de Sonda_marte.py (NumPy vs MY_FUNCIONES)
    print("=== 1. VERIFICACIÓN DE LOS 6 APARTADOS (Sonda_marte.py vs MY_FUNCIONES.py) ===")

    # Apartado 1: Balance de masas
    A_masas = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -2.0, 0.0]])
    b_masas = np.array([50000.0, 15000.0, 0.0])
    err_ap1_lu = np.max(np.abs(lu(A_masas, b_masas) - res["masas"]))
    err_ap1_gauss = np.max(np.abs(gauss(A_masas, b_masas) - res["masas"]))
    print(f"Apartado 1 (LU vs np.linalg.solve)       : {err_ap1_lu:.2e}")
    assert err_ap1_lu < tol and err_ap1_gauss < tol

    # Apartado 2: Calibración Pitot
    theta_0_mf, theta_1_mf = my_regresion_lineal(sm.V_sensor, sm.P_sensor)
    err_ap2 = max(abs(theta_1_mf - res["theta_1"]), abs(theta_0_mf - res["theta_0"]))
    print(f"Apartado 2 (regresión vs np.polyfit)     : {err_ap2:.2e}")
    assert err_ap2 < tol

    # Apartado 3: Altitud h(t)
    err_ap3_trap = np.max(np.abs(my_trapecio_acumulado(sm.t_vuelo, sm.v_vuelo) - res["h_vuelo"]))
    err_ap3_simp = abs(my_simpson_datos(sm.t_vuelo, sm.v_vuelo) - res["h_simpson"])
    print(f"Apartado 3 (trapecio y Simpson vs NumPy) : {max(err_ap3_trap, err_ap3_simp):.2e}")
    assert err_ap3_trap < tol and err_ap3_simp < tol

    # Apartado 4: Densidad atmosférica
    rho_mf = my_interpolacion_1D_vec(sm.altitudes_tab, sm.densidades_tab, res["h_vuelo"])
    err_ap4 = np.max(np.abs(rho_mf - res["rho_vuelo"]))
    print(f"Apartado 4 (interp 1D vs np.interp)      : {err_ap4:.2e}")
    assert err_ap4 < tol

    # Apartado 5: Aceleración a(t) con 3 puntos (adelantada, centrada y atrasada)
    a_mf = my_diferencias_finitas(sm.t_vuelo, sm.v_vuelo)
    err_ap5 = np.max(np.abs(a_mf - res["a_vuelo"]))
    print(f"Apartado 5 (3 puntos vs np.gradient)     : {err_ap5:.2e}")
    assert err_ap5 < tol

    # Apartado 6: Instante crítico (Newton-Raphson, Secante y Bisección)
    f_crit = lambda t: sm.velocidad_teorica(t) - 340.0
    t_nr, it_nr = my_newton_raphson(f_crit, sm.derivada_velocidad, x0=60.0)
    t_sec, it_sec = my_secante(f_crit, x0=25.0, x1=35.0)
    t_bis, it_bis = my_biseccion(f_crit, a=0.0, b=120.0)
    print(f"Apartado 6 (Newton vs Sonda_marte)       : {abs(t_nr - res['t_crit']):.2e} ({it_nr} iter)")
    print(f"Apartado 6 (Secante vs Sonda_marte)      : {abs(t_sec - res['t_crit']):.2e} ({it_sec} iter)")
    print(f"Apartado 6 (Bisección vs Sonda_marte)    : {abs(t_bis - res['t_crit']):.2e} ({it_bis} iter)")
    assert abs(t_nr - res["t_crit"]) < tol
    assert abs(t_sec - res["t_crit"]) < tol
    assert abs(t_bis - res["t_crit"]) < tol

    # 2. Verificación del resto de métodos de MY_FUNCIONES.py
    print("\n=== 2. VERIFICACIÓN DE MÉTODOS ADICIONALES DE MY_FUNCIONES.py ===")

    # Métodos iterativos (Jacobi y Gauss-Seidel)
    A_diag = np.array([
        [10, -1,  2,  0],
        [-1, 11, -1,  3],
        [ 2, -1, 10, -1],
        [ 0,  3, -1,  8],
    ], dtype=float)
    b_diag = np.array([6, 25, -11, 15], dtype=float)
    x_ref = np.linalg.solve(A_diag, b_diag)
    x_jac, it_j, _ = jacobi(A_diag, b_diag)
    x_gs, it_gs, _ = gauss_seidel(A_diag, b_diag)
    print(f"Jacobi ({it_j} iter) / Gauss-Seidel ({it_gs} iter)   : "
          f"{np.max(np.abs(x_jac - x_ref)):.2e} / {np.max(np.abs(x_gs - x_ref)):.2e}")
    assert np.max(np.abs(x_jac - x_ref)) < tol and np.max(np.abs(x_gs - x_ref)) < tol

    # Interpolación polinómica (Vandermonde, Lagrange y 1D escalar)
    x_n = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y_n = np.array([1.0, 2.0, 0.0, 5.0, 4.0, 3.0])
    xp = np.linspace(0.0, 5.0, 50)
    yp_ref = np.polyval(np.polyfit(x_n, y_n, len(x_n) - 1), xp)
    assert np.max(np.abs(my_interpolacion_polinomica(x_n, y_n, xp) - yp_ref)) < tol
    assert np.max(np.abs(my_interpolacion_lagrange(x_n, y_n, xp) - yp_ref)) < tol
    assert abs(my_interpolacion_1D(x_n, y_n, 2.5) - np.interp(2.5, x_n, y_n)) < tol
    print("Vandermonde, Lagrange e Interp 1D        : OK")

    # Integración Newton-Cotes (q = 0, 1, 2) y derivadas de 3 puntos individuales
    f_cuad = lambda x: 3.0 * x**2 + 2.0 * x + 1.0
    df_cuad = lambda x: 6.0 * x + 2.0
    assert abs(my_integracion_numerica(f_cuad, 0.0, 2.0, N=2, q=2) - 14.0) < tol
    assert abs(my_derivada_3puntos_adelantada(f_cuad, 0.0, h=0.1) - df_cuad(0.0)) < tol
    assert abs(my_derivada_3puntos_centrada(f_cuad, 1.0, h=0.1) - df_cuad(1.0)) < tol
    assert abs(my_derivada_3puntos_atrasada(f_cuad, 2.0, h=0.1) - df_cuad(2.0)) < tol
    print("Newton-Cotes y derivadas 3 puntos        : OK")

    print("\nTODAS LAS VERIFICACIONES COINCIDEN CON NUMPY")


if __name__ == "__main__":
    ejecutar_verificaciones()