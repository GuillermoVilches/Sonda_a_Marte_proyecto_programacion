# =============================================================================
# 1. UTILIDADES BÁSICAS (Equivalentes propios a funciones de NumPy)
# =============================================================================

def MY_linspace(inicio, fin, n):
    """Equivalente propio a np.linspace(inicio, fin, n)."""
    if n == 1:
        return [float(inicio)]
    paso = (fin - inicio) / (n - 1)
    return [float(inicio + i * paso) for i in range(n)]


def MY_suma(lista):
    """Equivalente propio a np.sum(lista)."""
    total = 0.0
    for valor in lista:
        total += float(valor)
    return total


def MY_media(lista):
    """Equivalente propio a np.mean(lista)."""
    return MY_suma(lista) / len(lista)


def MY_maximo(lista):
    """Equivalente propio a np.max(lista)."""
    mayor = float(lista[0])
    for valor in lista[1:]:
        if valor > mayor:
            mayor = float(valor)
    return mayor


def MY_argmax(lista):
    """Equivalente propio a np.argmax(lista): devuelve el índice del máximo."""
    indice_mayor = 0
    mayor = float(lista[0])
    for i in range(1, len(lista)):
        if lista[i] > mayor:
            mayor = float(lista[i])
            indice_mayor = i
    return indice_mayor


def MY_producto_escalar(u, v):
    """Equivalente propio a np.dot(u, v)."""
    total = 0.0
    for a, b in zip(u, v):
        total += float(a) * float(b)
    return total


def MY_suma_acumulada(lista):
    """Equivalente propio a np.cumsum(lista)."""
    resultado = []
    acumulado = 0.0
    for valor in lista:
        acumulado += float(valor)
        resultado.append(acumulado)
    return resultado


def MY_error_maximo(a, b):
    """Equivalente propio a np.max(np.abs(a - b)) para escalares o listas."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    diferencias = [abs(float(x) - float(y)) for x, y in zip(a, b)]
    return MY_maximo(diferencias)


# =============================================================================
# 2. MÉTODOS NUMÉRICOS DEL PROYECTO (Sin usar NumPy)
# =============================================================================

def MY_gauss(A, b):
    """Equivalente propio a np.linalg.solve(A, b) por Gauss con pivoteo parcial."""
    n = len(b)
    # Construimos una copia de la matriz ampliada [A | b]
    M = [[float(x) for x in A[i]] + [float(b[i])] for i in range(n)]

    # Fase 1: Eliminación hacia adelante
    for k in range(n - 1):
        # Pivoteo parcial: buscamos el mayor valor absoluto en la columna k
        fila_pivote = k
        max_valor = abs(M[k][k])
        for i in range(k + 1, n):
            if abs(M[i][k]) > max_valor:
                max_valor = abs(M[i][k])
                fila_pivote = i

        if max_valor < 1e-12:
            raise ValueError("El sistema no tiene solución única (pivote nulo).")

        # Intercambiamos filas si hace falta
        if fila_pivote != k:
            M[k], M[fila_pivote] = M[fila_pivote], M[k]

        # Hacemos ceros debajo del pivote
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            for j in range(k, n + 1):
                M[i][j] = M[i][j] - factor * M[k][j]

    if abs(M[n - 1][n - 1]) < 1e-12:
        raise ValueError("El sistema no tiene solución única.")

    # Fase 2: Sustitución regresiva
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        suma = MY_producto_escalar(M[i][i + 1:n], x[i + 1:n])
        x[i] = (M[i][n] - suma) / M[i][i]

    return x


def MY_regresion_lineal(x, y):
    """Equivalente propio a np.polyfit(x, y, 1) usando mínimos cuadrados y MY_gauss."""
    n_datos = float(len(x))
    x_cuad = [xi ** 2 for xi in x]
    xy = [xi * yi for xi, yi in zip(x, y)]

    # Sistema normal 2x2: A * [pendiente, ordenada] = b
    A = [
        [MY_suma(x_cuad), MY_suma(x)],
        [MY_suma(x),      n_datos],
    ]
    b = [MY_suma(xy), MY_suma(y)]

    pendiente, ordenada = MY_gauss(A, b)
    y_ajustada = [pendiente * xi + ordenada for xi in x]

    # Coeficiente de determinación R^2
    media_y = MY_media(y)
    ss_res = MY_suma([(yi - y_ai) ** 2 for yi, y_ai in zip(y, y_ajustada)])
    ss_tot = MY_suma([(yi - media_y) ** 2 for yi in y])
    r2 = 1.0 - (ss_res / ss_tot)

    return pendiente, ordenada, y_ajustada, r2


def MY_trapecio_acumulado(t, y):
    """Equivalente propio a la integral acumulada con regla del trapecio."""
    areas = []
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        area_tramo = 0.5 * (y[i] + y[i + 1]) * dt
        areas.append(area_tramo)
    return [0.0] + MY_suma_acumulada(areas)


def MY_interpolacion_lineal(x_eval, x_tab, y_tab):
    """Equivalente propio a np.interp(x_eval, x_tab, y_tab) por tramos."""
    def interpolar_punto(x):
        if x <= x_tab[0]:
            return float(y_tab[0])
        if x >= x_tab[-1]:
            return float(y_tab[-1])

        for i in range(len(x_tab) - 1):
            if x_tab[i] <= x <= x_tab[i + 1]:
                x0, x1 = x_tab[i], x_tab[i + 1]
                y0, y1 = y_tab[i], y_tab[i + 1]
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return float(y_tab[-1])

    if isinstance(x_eval, (int, float)):
        return interpolar_punto(float(x_eval))
    return [interpolar_punto(float(val)) for val in x_eval]


def MY_derivacion_finitas(t, y):
    """Equivalente propio a np.gradient(y, t) con diferencias finitas."""
    n = len(y)
    dy = [0.0] * n
    dy[0] = (y[1] - y[0]) / (t[1] - t[0])                  # Adelantada (extremo inicial)
    for i in range(1, n - 1):
        dy[i] = (y[i + 1] - y[i - 1]) / (t[i + 1] - t[i - 1])  # Central (interior)
    dy[n - 1] = (y[n - 1] - y[n - 2]) / (t[n - 1] - t[n - 2])  # Atrasada (extremo final)
    return dy


def MY_newton_raphson(f, df, x0, tol=1e-9, max_iter=100):
    """Halla la raíz de f(x) = 0 partiendo de x0 mediante Newton-Raphson."""
    x = float(x0)
    for iteracion in range(1, max_iter + 1):
        fx = f(x)
        if abs(fx) < tol:
            return x, iteracion - 1

        dfx = df(x)
        if abs(dfx) < 1e-12:
            raise ZeroDivisionError("Derivada nula en MY_newton_raphson.")

        x = x - fx / dfx

    return x, max_iter