import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
import MY_FUNCIONES as mf

# Fuentes grandes para que los números de los ejes se lean bien en las diapositivas
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 11,
})

ESTILO_CAJA = {
    "boxstyle": "round,pad=0.5",
    "facecolor": "#fffdf2",
    "edgecolor": "#5c6b73",
    "alpha": 0.95,
}


def configurar_ejes(ax, titulo, xlabel, ylabel):
    ax.set_title(titulo, fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=13, fontweight="bold")
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(True, linestyle="--", alpha=0.6)


def poner_caja_texto(ax, texto, x=0.02, y=0.96, alineacion="left"):
    ax.text(
        x, y, texto,
        transform=ax.transAxes,
        va="top", ha=alineacion,
        fontsize=10.2,
        bbox=ESTILO_CAJA,
    )


def dibujar_masas(ax, res):
    m_my = res["masas_my"]
    m_np = res["masas_np"]
    dif = mf.MY_error_maximo(m_my, m_np)

    nombres = ["Tanque 1 (m1)", "Tanque 2 (m2)", "Tanque 3 (m3)"]
    colores = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    barras = ax.bar(nombres, m_my, color=colores, edgecolor="black", width=0.52)
    ax.bar_label(barras, fmt="%.1f kg", padding=5, fontsize=12, fontweight="bold")
    ax.set_ylim(0, mf.MY_maximo(m_my) * 1.54)

    configurar_ejes(ax, "1. Balance de Masas (MY_gauss vs np.linalg.solve)", "Depósitos 1ª Etapa", "Masa [kg]")
    ax.grid(axis="x", visible=False)

    texto = (
        f"MY_gauss:       m1={m_my[0]:.2f} | m2={m_my[1]:.2f} | m3={m_my[2]:.2f} kg\n"
        f"Normal (NumPy): m1={m_np[0]:.2f} | m2={m_np[1]:.2f} | m3={m_np[2]:.2f} kg  (Dif.={dif:.1e})\n"
        f"Masa total = {mf.MY_suma(m_my):.1f} kg | Reparto positivo y equilibrado del propelente."
    )
    poner_caja_texto(ax, texto)


def dibujar_regresion(ax, res):
    V = res["V_sensor"]
    P = res["P_sensor"]
    dif = mf.MY_error_maximo(res["p_fit_my"], res["p_fit_np"])

    ax.scatter(V, P, color="#d62728", s=75, zorder=4, label="Datos laboratorio")
    ax.plot(V, res["p_fit_my"], color="#1f77b4", lw=2.8, label="MY_regresion_lineal")
    ax.plot(V, res["p_fit_np"], color="#111111", lw=1.6, linestyle="--", label="Normal (np.polyfit)")

    configurar_ejes(ax, "2. Calibración Tubo Pitot (MY vs np.polyfit)", "Voltaje V [V]", "Presión P [kPa]")
    ax.legend(loc="lower right")

    texto = (
        f"MY_regresion:   P = {res['pend_my']:.4f}·V {res['ord_my']:+.4f}  (R² = {res['r2_my']:.6f})\n"
        f"Normal (NumPy): P = {res['pend_np']:.4f}·V {res['ord_np']:+.4f}  (Dif. máx = {dif:.1e})\n"
        "Sentido físico: Linealidad casi perfecta (R² ≈ 1), sensor fiable para vuelo."
    )
    poner_caja_texto(ax, texto)


def dibujar_altitud(ax, res):
    t = res["t_my"]
    h_km_my = [h / 1000.0 for h in res["h_my"]]
    h_km_np = [float(h) / 1000.0 for h in res["h_np"]]
    dif = mf.MY_error_maximo(res["h_my"], res["h_np"])

    ax.plot(t, h_km_my, color="#2ca02c", lw=3.0, label="MY_trapecio_acumulado")
    ax.plot(t, h_km_np, color="#111111", lw=1.6, linestyle="--", label="Normal (NumPy trapezoid)")
    ax.fill_between(t, h_km_my, color="#2ca02c", alpha=0.14)
    ax.axhline(30.0, color="gray", linestyle=":", lw=1.6, label="Límite tabla atmosférica (30 km)")

    configurar_ejes(ax, "3. Trayectoria h(t) (MY_trapecio vs NumPy)", "Tiempo t [s]", "Altitud h [km]")
    ax.legend(loc="lower right")

    texto = (
        f"MY_trapecio (120 s):  {res['h_my'][-1]:,.2f} m ({h_km_my[-1]:.2f} km)\n"
        f"Normal NumPy (120 s): {float(res['h_np'][-1]):,.2f} m (Dif. máx = {dif:.1e} m)\n"
        "Sentido físico: Supera los 100 km (línea de Kármán) en 2 minutos."
    )
    poner_caja_texto(ax, texto)


def dibujar_densidad(ax, res):
    t = res["t_my"]
    rho_my = res["rho_my"]
    rho_np = res["rho_np"]
    dif = mf.MY_error_maximo(rho_my, rho_np)

    indice_30km = 0
    for i in range(len(res["h_my"])):
        if res["h_my"][i] >= 30000.0:
            indice_30km = i
            break
    t_30km = t[indice_30km]

    ax.plot(t, rho_my, color="#9467bd", lw=3.0, label="MY_interpolacion_lineal")
    ax.plot(t, rho_np, color="#111111", lw=1.6, linestyle="--", label="Normal (np.interp)")
    ax.axvline(t_30km, color="#d62728", linestyle=":", lw=1.8, label=f"h = 30 km (t ≈ {t_30km:.0f} s)")

    configurar_ejes(ax, "4. Densidad Atmosférica ρ(t) (MY vs np.interp)", "Tiempo t [s]", "Densidad ρ [kg/m³]")
    ax.legend(loc="center right")

    texto = (
        f"MY_interp:  ρ(0 s)={rho_my[0]:.3f} → ρ(30 km)={rho_my[-1]:.3f} kg/m³\n"
        f"Normal np:  ρ(0 s)={float(rho_np[0]):.3f} → ρ(30 km)={float(rho_np[-1]):.3f}  (Dif.={dif:.1e})\n"
        f"Acotado al límite de tabla desde t ≈ {t_30km:.0f} s para evitar densidades negativas."
    )
    poner_caja_texto(ax, texto, x=0.98, y=0.96, alineacion="right")


def dibujar_aceleracion(ax, res):
    t = res["t_my"]
    a_my = res["a_my"]
    a_np = res["a_np"]
    dif = mf.MY_error_maximo(a_my, a_np)

    idx_max = mf.MY_argmax(a_my)
    a_max_my = a_my[idx_max]
    a_max_np = float(a_np[idx_max])
    t_max = t[idx_max]

    ax.plot(t, a_my, color="#ff7f0e", lw=3.0, label="MY_derivacion_finitas")
    ax.plot(t, a_np, color="#111111", lw=1.6, linestyle="--", label="Normal (np.gradient)")
    ax.scatter([t_max], [a_max_my], color="#d62728", s=80, zorder=4, label=f"Máximo ({a_max_my:.2f} m/s²)")
    ax.set_ylim(0, a_max_my * 1.48)

    configurar_ejes(ax, "5. Aceleración Estructural a(t) (MY vs np.gradient)", "Tiempo t [s]", "Aceleración a [m/s²]")
    ax.legend(loc="upper right")

    texto = (
        f"MY_derivación: a_max = {a_max_my:.4f} m/s² ({a_max_my / res['g']:.2f} g) en t = {t_max:.0f} s\n"
        f"Normal NumPy:  a_max = {a_max_np:.4f} m/s²  (Dif. máx = {dif:.1e} m/s²)\n"
        "Sentido físico: Carga axial de ~3.2 g, segura para la estructura de la sonda."
    )
    poner_caja_texto(ax, texto)


def dibujar_mach(ax, res, v_target):
    t_fino = mf.MY_linspace(0.0, 120.0, 500)
    v_fino = [res["velocidad_teorica"](ti) for ti in t_fino]

    t_crit_my, iters = res["calcular_t_crit_MY"](v_target)
    t_crit_np = res["calcular_t_crit_normal"](v_target)
    dif = mf.MY_error_maximo(t_crit_my, t_crit_np)

    ax.plot(t_fino, v_fino, color="#1f77b4", lw=2.5, label="Velocidad teórica v(t)")
    ax.axhline(v_target, color="#d62728", linestyle="--", lw=1.5, label=f"v_target = {v_target:.0f} m/s")
    ax.axvline(t_crit_my, color="#2ca02c", linestyle=":", lw=1.9, label=f"t_crit = {t_crit_my:.2f} s")
    ax.scatter([t_crit_my], [v_target], color="#d62728", s=90, zorder=5)

    configurar_ejes(ax, "6. Instante Crítico (MY_newton_raphson vs Normal)", "Tiempo t [s]", "Velocidad v [m/s]")
    ax.legend(loc="lower right")

    mach = v_target / 340.0
    texto = (
        f"Objetivo: v = {v_target:.0f} m/s (≈ Mach {mach:.2f})\n"
        f"MY_newton_raphson: t = {t_crit_my:.5f} s ({iters} iter. desde t0=60 s)\n"
        f"Normal (analítico): t = {t_crit_np:.5f} s  (Dif. = {dif:.1e} s)"
    )
    poner_caja_texto(ax, texto)


def lanzar_dashboard(resultados):
    """Abre la interfaz interactiva con menú lateral y deslizador para el Apartado 6."""
    fig, ax = plt.subplots(figsize=(12.6, 7.0))
    fig.canvas.manager.set_window_title("Dashboard Telemetría - Misión Sonda a Marte (Ares-I)")
    fig.subplots_adjust(left=0.28, bottom=0.19, right=0.96, top=0.90)

    vistas = {
        "1. Balance Masas": dibujar_masas,
        "2. Calibración Pitot": dibujar_regresion,
        "3. Trayectoria h(t)": dibujar_altitud,
        "4. Densidad ρ(t)": dibujar_densidad,
        "5. Aceleración a(t)": dibujar_aceleracion,
        "6. Mach Objetivo": None,
    }

    ax_radio = fig.add_axes([0.02, 0.28, 0.21, 0.50], facecolor="#f2f5f9")
    ax_radio.set_title("Apartados Misión", fontsize=12, fontweight="bold", pad=8)
    radio = RadioButtons(ax_radio, list(vistas.keys()), active=0)

    ax_slider = fig.add_axes([0.32, 0.05, 0.58, 0.045], facecolor="#e9eff6")
    slider_v = Slider(ax_slider, "v_target [m/s]", 300.0, 1000.0, valinit=340.0, valstep=1.0)
    slider_v.label.set_fontsize(12)
    slider_v.valtext.set_fontsize(12)

    def cambiar_vista(nombre_vista):
        es_apartado_6 = (nombre_vista == "6. Mach Objetivo")
        ax_slider.set_visible(es_apartado_6)
        slider_v.active = es_apartado_6

        ax.clear()
        if es_apartado_6:
            dibujar_mach(ax, resultados, slider_v.val)
        else:
            vistas[nombre_vista](ax, resultados)
        fig.canvas.draw_idle()

    def mover_slider(nuevo_valor):
        if radio.value_selected == "6. Mach Objetivo":
            ax.clear()
            dibujar_mach(ax, resultados, nuevo_valor)
            fig.canvas.draw_idle()

    radio.on_clicked(cambiar_vista)
    slider_v.on_changed(mover_slider)

    cambiar_vista("1. Balance Masas")
    plt.show()