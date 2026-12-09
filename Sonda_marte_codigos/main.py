from Fisica import ejecutar_analisis_mision
from gui_sonda_marte import lanzar_dashboard

if __name__ == "__main__":
    resultados = ejecutar_analisis_mision()
    lanzar_dashboard(resultados)