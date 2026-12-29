import math


def parametros_db2():
    """
    Fundamento en la tesis y literatura:
    - Sección 3.2.3, Ecuaciones (3.10)-(3.12) (págs. 64-65) y Sección 5.8.1,
      Ecuaciones (5.17)-(5.18) y (5.22)-(5.23) (págs. 101-102) de main.pdf.
    - Artículo original citado en la Bibliografía [2]: A. Cohen, I. Daubechies y
      P. Vial (1993), "Wavelets on the Interval and Fast Wavelet Transforms",
      Applied and Computational Harmonic Analysis 1, 54-81:
        * Tabla 3 (pág. 74): Filtros de borde ortonormales H_izq, G_izq, H_der, G_der.
        * Sección 5 y Tabla 5 (págs. 76-80, Ec. 5.4-5.5): Matrices de precondicionamiento
          de extremos A_left, A_right y sus inversas A_left_inv, A_right_inv para N = 2.
    """
    h_1 = (1.0 + math.sqrt(3.0)) / (4.0 * math.sqrt(2.0))
    h0 = (3.0 + math.sqrt(3.0)) / (4.0 * math.sqrt(2.0))
    h1 = (3.0 - math.sqrt(3.0)) / (4.0 * math.sqrt(2.0))
    h2 = (1.0 - math.sqrt(3.0)) / (4.0 * math.sqrt(2.0))

    m0_int = [h_1, h0, h1, h2]
    g_int = [-h2, h1, -h0, h_1]

    H_izq = [
        [0.60333251, 0.69089553, -0.39831299, 0.0, 0.0],
        [0.03751746, 0.45732766, 0.85008810, 0.22382035, -0.12922274],
    ]
    G_izq = [
        [-0.79654351, 0.54639271, -0.25879224, 0.0, 0.0],
        [0.01003722, 0.12235104, 0.22742811, -0.83660292, 0.48301292],
    ]
    H_der = [
        [0.44314905, 0.76755667, 0.37495533, 0.19015142, -0.19423341],
        [0.0, 0.0, 0.23038904, 0.43489700, 0.87050875],
    ]
    G_der = [
        [0.23155760, 0.40106952, -0.71758000, -0.36390696, 0.37171897],
        [0.0, 0.0, -0.53982250, 0.80142296, -0.25751292],
    ]

    # Matrices de precondicionamiento de bordes para N = 2 (Cohen, Daubechies y Vial,
    # 1993, Sección 5, págs. 78-80 y Tabla 5, expresadas en la base de muestras directas
    # de los extremos [c_0, c_1]^T y [c_{N-2}, c_{N-1}]^T para que toda sucesión
    # polinomial constante o lineal produzca d_j[p] = 0 en todas las escalas):
    A_izq = [
        [0.32489402, 0.03715808],
        [0.0, 1.00144548],
    ]
    A_izq_inv = [
        [3.07792671, -0.11420478],
        [0.0, 0.99855660],
    ]
    A_der = [
        [1.08984303, 0.0],
        [-0.80081330, 2.09629292],
    ]
    A_der_inv = [
        [0.91756332, 0.0],
        [0.35052206, 0.47703257],
    ]

    return (
        m0_int,
        g_int,
        H_izq,
        G_izq,
        H_der,
        G_der,
        A_izq,
        A_izq_inv,
        A_der,
        A_der_inv,
    )


def precondicionar_db2_1d(senal, params_db2):
    """
    Fundamento: Cohen, Daubechies y Vial (1993), Sección 5, págs. 78-80 (Tabla 5).
    Aplica las matrices de prefiltrado A_izq a las primeras 2 muestras y A_der
    a las últimas 2 muestras antes de iniciar la cascada multirresolución.
    """
    A_izq = params_db2[6]
    A_der = params_db2[8]
    s = list(senal)
    N = len(s)

    s0 = A_izq[0][0] * s[0] + A_izq[0][1] * s[1]
    s1 = A_izq[1][0] * s[0] + A_izq[1][1] * s[1]
    s[0], s[1] = s0, s1

    sN2 = A_der[0][0] * s[N - 2] + A_der[0][1] * s[N - 1]
    sN1 = A_der[1][0] * s[N - 2] + A_der[1][1] * s[N - 1]
    s[N - 2], s[N - 1] = sN2, sN1

    return s


def poscondicionar_db2_1d(senal, params_db2):
    """
    Fundamento: Cohen, Daubechies y Vial (1993), Sección 5, págs. 78-80 (Tabla 5).
    Invierte el precondicionamiento aplicando A_izq_inv a las primeras 2 muestras
    y A_der_inv a las últimas 2 muestras tras finalizar la reconstrucción multiescala.
    """
    A_izq_inv = params_db2[7]
    A_der_inv = params_db2[9]
    s = list(senal)
    N = len(s)

    s0 = A_izq_inv[0][0] * s[0] + A_izq_inv[0][1] * s[1]
    s1 = A_izq_inv[1][0] * s[0] + A_izq_inv[1][1] * s[1]
    s[0], s[1] = s0, s1

    sN2 = A_der_inv[0][0] * s[N - 2] + A_der_inv[0][1] * s[N - 1]
    sN1 = A_der_inv[1][0] * s[N - 2] + A_der_inv[1][1] * s[N - 1]
    s[N - 2], s[N - 1] = sN2, sN1

    return s


def descomposicion_db2_1d(senal, params_db2):
    """
    Fundamento en la tesis: Sección 3.2.3, Ecuaciones (3.6)-(3.8) (págs. 63-64) y
    Sección 5.8.1, Ecuaciones (5.19)-(5.21) y código de la pág. 103.
    """
    m0_int, g_int, H_izq, G_izq, H_der, G_der = params_db2[:6]
    N = len(senal)
    if N < 8 or N % 2 != 0:
        raise ValueError(
            f"La descomposición Db2 con filtros de frontera requiere N >= 8 par (actual: N={N})."
        )
    mitad = N // 2
    a = [0.0] * mitad
    d = [0.0] * mitad

    # 1. Frontera izquierda (p = 0, 1) - Ecuaciones (5.19) y (5.20)
    for l in range(5):
        a[0] += H_izq[0][l] * senal[l]
        a[1] += H_izq[1][l] * senal[l]
        d[0] += G_izq[0][l] * senal[l]
        d[1] += G_izq[1][l] * senal[l]

    # 2. Región interior (p = 2, ..., mitad - 3) - Ecuación (5.21)
    for p in range(2, mitad - 2):
        base = 2 * p - 1
        for k in range(4):
            a[p] += m0_int[k] * senal[base + k]
            d[p] += g_int[k] * senal[base + k]

    # 3. Frontera derecha (p = mitad - 2, mitad - 1) - Ecuaciones (5.22) y (5.23)
    for l in range(5):
        idx = N - 5 + l
        a[mitad - 2] += H_der[0][l] * senal[idx]
        a[mitad - 1] += H_der[1][l] * senal[idx]
        d[mitad - 2] += G_der[0][l] * senal[idx]
        d[mitad - 1] += G_der[1][l] * senal[idx]

    return a, d


def reconstruccion_db2_1d(a, d, params_db2):
    """
    Fundamento en la tesis: Sección 3.2.3, Ecuación (3.9) (pág. 64) y
    Sección 5.8.1, Ecuación (5.24) (pág. 102):
    a_j = (H^borde)^T a_{j+1} + (G^borde)^T d_{j+1}.
    """
    m0_int, g_int, H_izq, G_izq, H_der, G_der = params_db2[:6]
    mitad = len(a)
    N = mitad * 2
    if N < 8:
        raise ValueError(
            f"La reconstrucción Db2 con filtros de frontera requiere longitud N >= 8 (actual: N={N})."
        )
    senal_reconstruida = [0.0] * N

    # 1. Contribución transpuesta de la frontera izquierda
    for l in range(5):
        senal_reconstruida[l] += H_izq[0][l] * a[0] + H_izq[1][l] * a[1]
        senal_reconstruida[l] += G_izq[0][l] * d[0] + G_izq[1][l] * d[1]

    # 2. Contribución transpuesta de la región interior
    for p in range(2, mitad - 2):
        base = 2 * p - 1
        for k in range(4):
            senal_reconstruida[base + k] += m0_int[k] * a[p] + g_int[k] * d[p]

    # 3. Contribución transpuesta de la frontera derecha
    for l in range(5):
        idx = N - 5 + l
        senal_reconstruida[idx] += (
            H_der[0][l] * a[mitad - 2] + H_der[1][l] * a[mitad - 1]
        )
        senal_reconstruida[idx] += (
            G_der[0][l] * d[mitad - 2] + G_der[1][l] * d[mitad - 1]
        )

    return senal_reconstruida
