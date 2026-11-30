"""
Resolución de sistemas de ecuaciones lineales Ax = b, regresión, interpolación e integración

Métodos directos:       Eliminación de Gauss (con pivoteo parcial), Factorización LU (PA = LU)
Métodos iterativos:     Jacobi, Gauss-Seidel
Regresión e interp.:    Regresión lineal, Interpolación polinómica (Vandermonde y Lagrange), Interpolación 1D
Integración numérica:   Fórmulas compuestas de Newton-Cotes (q = 0, 1, 2)
"""

import numpy as np


# ---------------------------------------------------------------------------
# MÉTODOS DIRECTOS
# ---------------------------------------------------------------------------

def gauss(A, b):
    """Eliminación de Gauss con pivoteo parcial y sustitución hacia atrás."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    # Eliminación hacia adelante
    for k in range(n - 1):
        # Pivoteo parcial: fila con mayor valor absoluto en la columna k
        p = k + np.argmax(np.abs(A[k:, k]))
        if abs(A[p, k]) < 1e-12:
            raise ValueError("La matriz es singular (o casi singular).")
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]

        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]

    if abs(A[n - 1, n - 1]) < 1e-12:
        raise ValueError("La matriz es singular (o casi singular).")

    # Sustitución hacia atrás
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


def lu_descomposicion(A):
    """Devuelve P, L, U tales que P·A = L·U (Doolittle con pivoteo parcial)."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    L = np.eye(n)
    U = A.copy()
    P = np.eye(n)

    for k in range(n - 1):
        p = k + np.argmax(np.abs(U[k:, k]))
        if abs(U[p, k]) < 1e-12:
            raise ValueError("La matriz es singular (o casi singular).")
        if p != k:
            U[[k, p]] = U[[p, k]]
            P[[k, p]] = P[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]

        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]

    if abs(U[n - 1, n - 1]) < 1e-12:
        raise ValueError("La matriz es singular (o casi singular).")
    return P, L, U


def lu(A, b):
    """Resuelve Ax = b mediante PA = LU: Ly = Pb (adelante) y Ux = y (atrás)."""
    b = np.array(b, dtype=float)
    n = len(b)
    P, L, U = lu_descomposicion(A)
    pb = P @ b

    # Sustitución hacia adelante: L y = P b
    y = np.zeros(n)
    for i in range(n):
        y[i] = pb[i] - L[i, :i] @ y[:i]

    # Sustitución hacia atrás: U x = y
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


# ---------------------------------------------------------------------------
# MÉTODOS ITERATIVOS
# ---------------------------------------------------------------------------

def _verificar_iterativo(A, b, x0):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    if np.any(np.abs(np.diag(A)) < 1e-12):
        raise ValueError("Hay ceros en la diagonal; reordena las ecuaciones.")
    return A, b, x


def es_diagonal_dominante(A):
    """Condición suficiente (no necesaria) de convergencia."""
    A = np.abs(np.array(A, dtype=float))
    d = np.diag(A)
    return bool(np.all(d >= A.sum(axis=1) - d))


def jacobi(A, b, x0=None, tol=1e-8, max_iter=1000):
    """Método de Jacobi. Devuelve (solución, iteraciones, error)."""
    A, b, x = _verificar_iterativo(A, b, x0)
    D = np.diag(A)
    R = A - np.diagflat(D)

    for k in range(1, max_iter + 1):
        x_nuevo = (b - R @ x) / D
        error = np.linalg.norm(x_nuevo - x, np.inf)
        x = x_nuevo
        if error < tol:
            return x, k, error
    raise RuntimeError(f"Jacobi no convergió en {max_iter} iteraciones "
                       f"(último error: {error:.2e}).")


def gauss_seidel(A, b, x0=None, tol=1e-8, max_iter=1000):
    """Método de Gauss-Seidel. Devuelve (solución, iteraciones, error)."""
    A, b, x = _verificar_iterativo(A, b, x0)
    n = len(b)

    for k in range(1, max_iter + 1):
        x_viejo = x.copy()
        for i in range(n):
            s1 = A[i, :i] @ x[:i]                 # valores nuevos
            s2 = A[i, i + 1:] @ x_viejo[i + 1:]   # valores de la iteración anterior
            x[i] = (b[i] - s1 - s2) / A[i, i]
        error = np.linalg.norm(x - x_viejo, np.inf)
        if error < tol:
            return x, k, error
    raise RuntimeError(f"Gauss-Seidel no convergió en {max_iter} iteraciones "
                       f"(último error: {error:.2e}).")


# ---------------------------------------------------------------------------
# REGRESIÓN LINEAL E INTERPOLACIÓN
# ---------------------------------------------------------------------------

def vandermonde(x, N, M):
    """Construye la matriz de Vandermonde de dimensión M x N."""
    return np.array([[x[j]**i for i in range(N)] for j in range(M)], dtype=float)


def polynomial(w, x):
    """Evalúa P(x) = sum(w[k] * x**k)."""
    if type(x) == list:
        x = np.array(x, dtype=float)
    N = len(w)
    return sum(w[k] * x**k for k in range(N))


def my_regresion_lineal(x, y):
    """Calcula y = theta_1 * x + theta_0 por mínimos cuadrados usando nuestro solver LU."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack((np.ones_like(x), x))
    theta = lu(X.T @ X, X.T @ y)
    return float(theta[0]), float(theta[1])


def my_interpolacion_polinomica(x, y, xp=None):
    """Interpolación polinómica de grado M - 1 mediante Vandermonde."""
    M = len(x)
    V = vandermonde(x, M, M)
    w = gauss(V, y)

    if xp is None:
        return w
    return polynomial(w, xp)


def my_interpolacion_lagrange(x, y, xp):
    """Interpolación polinómica mediante polinomios base de Lagrange."""
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    if isinstance(xp, list):
        xp = np.array(xp, dtype=float)

    M = len(x)
    P = 0.0
    for i in range(M):
        L = 1.0
        for j in range(M):
            if j != i:
                L = L * (xp - x[j]) / (x[i] - x[j])
        P = P + y[i] * L
    return P


def my_interpolacion_1D(x, y, xp):
    """Interpolación lineal a tramos en 1D sobre los nodos (x, y)."""
    xs = np.array(x, dtype=float)
    ys = np.array(y, dtype=float)
    M = len(xs)

    for i in range(M - 1):
        for j in range(i + 1, M):
            if xs[j] < xs[i]:
                (xs[i], xs[j]) = (xs[j], xs[i])
                (ys[i], ys[j]) = (ys[j], ys[i])

    if isinstance(xp, (np.ndarray, list)):
        yp = np.zeros(len(xp))
        for k, val in enumerate(xp):
            if val <= xs[0]:
                yp[k] = ys[0]
            elif val >= xs[M - 1]:
                yp[k] = ys[M - 1]
            else:
                for i in range(M - 1):
                    if xs[i] <= val <= xs[i + 1]:
                        yp[k] = ys[i] + (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) * (val - xs[i])
                        break
        return yp
    else:
        if xp <= xs[0]:
            return float(ys[0])
        elif xp >= xs[M - 1]:
            return float(ys[M - 1])
        else:
            for i in range(M - 1):
                if xs[i] <= xp <= xs[i + 1]:
                    return float(ys[i] + (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) * (xp - xs[i]))


def my_interpolacion_1D_vec(x, y, xp):
    """Interpolación lineal 1D vectorizada propia (sin bucles for ni np.interp)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    orden = np.argsort(x)
    xs = x[orden]
    ys = y[orden]

    xp_arr = np.asarray(xp, dtype=float)
    idx = np.searchsorted(xs, xp_arr, side="right") - 1
    idx = np.clip(idx, 0, len(xs) - 2)

    x0 = xs[idx]
    x1 = xs[idx + 1]
    y0 = ys[idx]
    y1 = ys[idx + 1]

    yp = y0 + (y1 - y0) / (x1 - x0) * (xp_arr - x0)
    yp = np.where(xp_arr <= xs[0], ys[0], yp)
    yp = np.where(xp_arr >= xs[-1], ys[-1], yp)
    return float(yp) if np.ndim(xp) == 0 else yp


# ---------------------------------------------------------------------------
# INTEGRACIÓN NUMÉRICA (q = 0, 1, 2 Y VERSIONES VECTORIZADAS)
# ---------------------------------------------------------------------------

def my_integracion_numerica(f, a, b, N=1000, q=1):
    """Aproxima la integral de f en [a, b] con N subintervalos para q = 0, 1, 2."""
    h = (b - a) / N
    y = np.array([f(a + h * i) for i in range(N + 1)], dtype=float)

    if q == 0:
        return h * np.sum(y[:N])
    elif q == 1:
        return h * (0.5 * y[0] + np.sum(y[1:N]) + 0.5 * y[N])
    elif q == 2:
        if N % 2 != 0:
            raise ValueError("Para q = 2 (Simpson), N debe ser un número par.")
        return (h / 3.0) * (y[0] + 4.0 * np.sum(y[1:N:2]) + 2.0 * np.sum(y[2:N:2]) + y[N])
    else:
        raise ValueError("El grado q debe ser 0, 1 o 2.")


def my_trapecio_acumulado(t, y):
    """Integración acumulada vectorizada por regla del trapecio sobre arrays (t, y)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    dt = np.diff(t)
    areas = 0.5 * (y[:-1] + y[1:]) * dt
    return np.concatenate(([0.0], np.cumsum(areas)))


def my_simpson_datos(t, y):
    """Integración total vectorizada por Simpson 1/3 compuesto sobre malla uniforme."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n_sub = len(t) - 1
    if n_sub < 2 or n_sub % 2 != 0:
        raise ValueError("Simpson requiere un número par de subintervalos (len(t) impar).")
    h = t[1] - t[0]
    if not np.allclose(np.diff(t), h):
        raise ValueError("Simpson sobre datos requiere paso temporal uniforme.")
    return float((h / 3.0) * (
        y[0] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]) + y[-1]
    ))


# ---------------------------------------------------------------------------
# DERIVACIÓN NUMÉRICA CON 3 PUNTOS (ADELANTADA, CENTRADA Y ATRASADA)
# ---------------------------------------------------------------------------

def my_derivada_3puntos_adelantada(f_o_y, x_o_t, h=None):
    """
    Derivada numérica de 3 puntos adelantada de 2.º orden O(h^2):
        f'(x) ≈ (-3*f(x) + 4*f(x+h) - f(x+2h)) / (2*h)
    Acepta tanto una función f(x) con paso h como arrays discretos (y, t).
    """
    if callable(f_o_y):
        paso = 1e-5 if h is None else float(h)
        x = np.asarray(x_o_t, dtype=float)
        res = (-3.0 * f_o_y(x) + 4.0 * f_o_y(x + paso) - f_o_y(x + 2.0 * paso)) / (2.0 * paso)
        return float(res) if np.ndim(x_o_t) == 0 else res

    y = np.asarray(f_o_y, dtype=float)
    t = np.asarray(x_o_t, dtype=float)
    paso = float(t[1] - t[0]) if h is None else float(h)
    return float((-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * paso))


def my_derivada_3puntos_centrada(f_o_y, x_o_t, h=None):
    """
    Derivada numérica de 3 puntos centrada de 2.º orden O(h^2):
        f'(x) ≈ (f(x+h) - f(x-h)) / (2*h)
    Acepta tanto una función f(x) con paso h como arrays discretos (y, t).
    """
    if callable(f_o_y):
        paso = 1e-5 if h is None else float(h)
        x = np.asarray(x_o_t, dtype=float)
        res = (f_o_y(x + paso) - f_o_y(x - paso)) / (2.0 * paso)
        return float(res) if np.ndim(x_o_t) == 0 else res

    y = np.asarray(f_o_y, dtype=float)
    t = np.asarray(x_o_t, dtype=float)
    paso = float(t[1] - t[0]) if h is None else float(h)
    return (y[2:] - y[:-2]) / (2.0 * paso)


def my_derivada_3puntos_atrasada(f_o_y, x_o_t, h=None):
    """
    Derivada numérica de 3 puntos atrasada de 2.º orden O(h^2):
        f'(x) ≈ (3*f(x) - 4*f(x-h) + f(x-2h)) / (2*h)
    Acepta tanto una función f(x) con paso h como arrays discretos (y, t).
    """
    if callable(f_o_y):
        paso = 1e-5 if h is None else float(h)
        x = np.asarray(x_o_t, dtype=float)
        res = (3.0 * f_o_y(x) - 4.0 * f_o_y(x - paso) + f_o_y(x - 2.0 * paso)) / (2.0 * paso)
        return float(res) if np.ndim(x_o_t) == 0 else res

    y = np.asarray(f_o_y, dtype=float)
    t = np.asarray(x_o_t, dtype=float)
    paso = float(t[1] - t[0]) if h is None else float(h)
    return float((3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * paso))


def my_diferencias_finitas(t, y):
    """
    Derivada numérica completa vectorizada de 2.º orden O(h^2) usando 3 puntos:
    - Nodo inicial (i = 0): derivada de 3 puntos adelantada.
    - Nodos interiores (1 <= i <= N-2): derivada de 3 puntos centrada.
    - Nodo final (i = N-1): derivada de 3 puntos atrasada.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < 3:
        raise ValueError("Se requieren al menos 3 puntos para diferencias finitas de 3 puntos.")
    if not np.allclose(np.diff(t), t[1] - t[0]):
        raise ValueError("Se requiere una malla temporal uniformemente espaciada.")
    h = float(t[1] - t[0])
    dy = np.empty_like(y)
    dy[0] = my_derivada_3puntos_adelantada(y, t, h)
    dy[1:-1] = my_derivada_3puntos_centrada(y, t, h)
    dy[-1] = my_derivada_3puntos_atrasada(y, t, h)
    return dy


# ---------------------------------------------------------------------------
# CEROS DE FUNCIONES: NEWTON-RAPHSON, SECANTE Y BISECCIÓN
# ---------------------------------------------------------------------------

def my_newton_raphson(f, df, x0, tol=1e-8, max_iter=50):
    """Búsqueda de raíz f(x) = 0 mediante Newton-Raphson. Devuelve (raíz, iteraciones)."""
    x = float(x0)
    for iteracion in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if abs(dfx) < 1e-12:
            raise ValueError("Derivada casi nula: Newton-Raphson no puede continuar.")
        x_nuevo = x - fx / dfx
        if abs(x_nuevo - x) < tol:
            return float(x_nuevo), iteracion
        x = x_nuevo
    raise RuntimeError(f"Newton-Raphson no convergió en {max_iter} iteraciones.")


def my_secante(f, x0, x1, tol=1e-8, max_iter=100):
    """Búsqueda de raíz f(x) = 0 mediante el método de la Secante. Devuelve (raíz, iteraciones)."""
    x0 = float(x0)
    x1 = float(x1)
    f0 = f(x0)
    f1 = f(x1)
    for iteracion in range(1, max_iter + 1):
        if abs(f1 - f0) < 1e-14:
            raise ValueError("Denominador casi nulo en el método de la secante.")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        if abs(x2 - x1) < tol:
            return float(x2), iteracion
        x0, f0 = x1, f1
        x1, f1 = x2, f(x2)
    raise RuntimeError(f"Secante no convergió en {max_iter} iteraciones.")


def my_biseccion(f, a, b, tol=1e-8, max_iter=100):
    """Búsqueda de raíz f(x) = 0 en [a, b] mediante Bisección. Devuelve (raíz, iteraciones)."""
    a = float(a)
    b = float(b)
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise ValueError("La función debe cambiar de signo en los extremos del intervalo [a, b].")
    if abs(fa) < tol:
        return a, 0
    if abs(fb) < tol:
        return b, 0
    for iteracion in range(1, max_iter + 1):
        c = 0.5 * (a + b)
        fc = f(c)
        if abs(fc) < tol or 0.5 * (b - a) < tol:
            return float(c), iteracion
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    raise RuntimeError(f"Bisección no convergió en {max_iter} iteraciones.")