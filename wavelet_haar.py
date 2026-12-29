import math


def filtros_haar():
    """
    Fundamento en la tesis: Ejemplo 3.4 (pág. 66), Ecuación (5.3) (pág. 87) y
    Sección 5.7.2 (pág. 97). Filtros ortonormales de longitud L = 2 (p = 1).
    """
    h = [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)]
    g = [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)]
    return h, g


def descomposicion_haar(senal, h, g):
    """
    Fundamento en la tesis: Ecuaciones (3.1) y (3.2) de la Sección 3.2.1 (pág. 61),
    Ecuaciones (5.4) y (5.5) (pág. 87) y Sección 5.7.2 (pág. 98).
    Convolución circular y submuestreo diádico sobre F_{N_j}.
    """
    N = len(senal)
    L = len(h)
    mitad = N // 2
    a = [0.0] * mitad
    d = [0.0] * mitad

    for p in range(mitad):
        for k in range(L):
            idx = (2 * p + L - 1 - k) % N
            a[p] += h[k] * senal[idx]
            d[p] += g[k] * senal[idx]
    return a, d


def reconstruccion_haar(a, d, h, g):
    """
    Fundamento en la tesis: Algoritmo de reconstrucción exacta de la Sección 3.2.1
    (pág. 61), Ecuación (5.13) (pág. 94) y Sección 5.7.2 (pág. 98).
    """
    N = len(a) * 2
    L = len(h)
    mitad = len(a)

    a_interp = [0.0] * N
    d_interp = [0.0] * N
    for p in range(mitad):
        a_interp[2 * p] = a[p]
        d_interp[2 * p] = d[p]

    senal_reconstruida = [0.0] * N
    for p in range(N):
        for k in range(L):
            idx = (p - k) % N
            senal_reconstruida[p] += (
                a_interp[idx] * h[L - 1 - k] + d_interp[idx] * g[L - 1 - k]
            )
    return senal_reconstruida
