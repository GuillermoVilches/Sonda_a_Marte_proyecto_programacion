import numpy as np
import MY_FUNCIONES as mf
import Fisica as fis


def mostrar_prueba(nombre, correcto, detalle):
    estado = "[ OK ]" if correcto else "[FALLO]"
    print(f"{estado} {nombre}")
    print(f"       {detalle}\n")
    return correcto


def verificar_todo():
    print("=" * 78)
    print("  VERIFICACIÓN COMPLETA: MY_FUNCIONES (0% NUMPY) FRENTE A NUMPY")
    print("=" * 78 + "\n")
    pruebas = []

    # -------------------------------------------------------------------------
    # BLOQUE A: UTILIDADES BÁSICAS REIMPLEMENTADAS DE NUMPY
    # -------------------------------------------------------------------------
    datos_prueba = [2.5, -1.0, 8.4, 3.2, 8.4, 0.5]
    datos_b = [1.0, 2.0, -0.5, 4.0, 1.5, 3.0]

    e_lin = mf.MY_error_maximo(mf.MY_linspace(0, 120, 121), np.linspace(0, 120, 121))
    e_sum = mf.MY_error_maximo(mf.MY_suma(datos_prueba), float(np.sum(datos_prueba)))
    e_med = mf.MY_error_maximo(mf.MY_media(datos_prueba), float(np.mean(datos_prueba)))
    e_max = mf.MY_error_maximo(mf.MY_maximo(datos_prueba), float(np.max(datos_prueba)))
    e_arg = abs(mf.MY_argmax(datos_prueba) - int(np.argmax(datos_prueba)))
    e_dot = mf.MY_error_maximo(mf.MY_producto_escalar(datos_prueba, datos_b), float(np.dot(datos_prueba, datos_b)))
    e_cum = mf.MY_error_maximo(mf.MY_suma_acumulada(datos_prueba), np.cumsum(datos_prueba))

    ok_basicas = max(e_lin, e_sum, e_med, e_max, e_arg, e_dot, e_cum) < 1e-12
    pruebas.append(mostrar_prueba(
        "0. Utilidades básicas MY_ vs NumPy (linspace, sum, mean, max, argmax, dot, cumsum)",
        ok_basicas,
        f"Error máximo global = {max(e_lin, e_sum, e_med, e_max, e_arg, e_dot, e_cum):.2e}",
    ))

    # -------------------------------------------------------------------------
    # BLOQUE B: LOS 6 APARTADOS DE LA SONDA A MARTE (MY_FUNCIONES vs NORMAL)
    # -------------------------------------------------------------------------
    res = fis.ejecutar_analisis_mision()

    err_1 = mf.MY_error_maximo(res["masas_my"], res["masas_np"])
    pruebas.append(mostrar_prueba(
        "1. MY_gauss vs np.linalg.solve",
        err_1 < 1e-10,
        f"MY = {[round(x, 2) for x in res['masas_my']]} | Dif. vs NumPy = {err_1:.2e}",
    ))

    err_2 = max(
        mf.MY_error_maximo(res["pend_my"], res["pend_np"]),
        mf.MY_error_maximo(res["ord_my"], res["ord_np"]),
    )
    pruebas.append(mostrar_prueba(
        "2. MY_regresion_lineal vs np.polyfit",
        err_2 < 1e-10,
        f"MY: m={res['pend_my']:.4f}, n={res['ord_my']:.4f} | Dif. vs NumPy = {err_2:.2e}",
    ))

    err_3 = mf.MY_error_maximo(res["h_my"], res["h_np"])
    pruebas.append(mostrar_prueba(
        "3. MY_trapecio_acumulado vs NumPy trapezoid",
        err_3 < 1e-9,
        f"MY: h(120s)={res['h_my'][-1]:.2f} m | Normal: {float(res['h_np'][-1]):.2f} m | Dif. = {err_3:.2e}",
    ))

    err_4 = mf.MY_error_maximo(res["rho_my"], res["rho_np"])
    pruebas.append(mostrar_prueba(
        "4. MY_interpolacion_lineal vs np.interp",
        err_4 < 1e-12,
        f"MY: ρ(0)={res['rho_my'][0]:.3f}, ρ(120)={res['rho_my'][-1]:.3f} | Dif. vs NumPy = {err_4:.2e}",
    ))

    err_5 = mf.MY_error_maximo(res["a_my"], res["a_np"])
    pruebas.append(mostrar_prueba(
        "5. MY_derivacion_finitas vs np.gradient",
        err_5 < 1e-12,
        f"MY: a_max={mf.MY_maximo(res['a_my']):.4f} m/s² | Dif. vs NumPy = {err_5:.2e}",
    ))

    velocidades = [300.0, 340.0, 600.0, 1000.0]
    errores_6 = []
    resumen_6 = []
    for v_obj in velocidades:
        t_my, iters = fis.calcular_tiempo_critico_MY(v_obj)
        t_np = fis.calcular_tiempo_critico_normal(v_obj)
        errores_6.append(mf.MY_error_maximo(t_my, t_np))
        resumen_6.append(f"v={v_obj:.0f}->MY={t_my:.3f}s/NP={t_np:.3f}s ({iters} it)")

    err_6 = mf.MY_maximo(errores_6)
    pruebas.append(mostrar_prueba(
        "6. MY_newton_raphson vs resolución normal (analítica con NumPy)",
        err_6 < 1e-8,
        f"{' | '.join(resumen_6)} | Dif. máx = {err_6:.2e} s",
    ))

    total = sum(pruebas)
    print("=" * 78)
    print(f"  RESULTADO FINAL: {total}/{len(pruebas)} PRUEBAS SUPERADAS")
    print("=" * 78)


if __name__ == "__main__":
    verificar_todo()