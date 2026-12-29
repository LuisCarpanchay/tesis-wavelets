import math
from wavelet_haar import descomposicion_haar, reconstruccion_haar
from wavelet_db2 import (
    descomposicion_db2_1d,
    reconstruccion_db2_1d,
    precondicionar_db2_1d,
    poscondicionar_db2_1d,
)


def transponer(matriz):
    return [list(columna) for columna in zip(*matriz)]


def calcular_niveles_maximos(filas, columnas, L):
    """
    Calcula el número máximo de niveles de descomposición deteniéndose en un
    bloque de aproximación de lado L = 2^l (última etapa: 2L -> L):
      - Haar (L = 2, l = 1): P - 1 niveles (igual que antes; último paso 4 -> 2).
      - Db2  (L = 4, l = 2): P - 2 niveles (permite descomponer el vector de longitud 8 -> 4).
    """
    N_min = min(filas, columnas)
    if N_min < 2 * L:
        return 0

    P = int(math.log2(N_min))
    l = int(math.log2(L))
    niveles_max = P - l
    return max(0, niveles_max)


# ==========================================================
# Métodos 2D originales de Haar (conservados intactos)
# ==========================================================


def descomposicion_haar_2d(matriz, h, g):
    """
    Fundamento en la tesis: Sección 5.2.1 (pág. 87) y Sección 5.7.2 (pág. 98).
    """
    filas_transformadas = []
    for fila in matriz:
        a, d = descomposicion_haar(fila, h, g)
        filas_transformadas.append(a + d)

    columnas = transponer(filas_transformadas)
    columnas_transformadas = []
    for col in columnas:
        a, d = descomposicion_haar(col, h, g)
        columnas_transformadas.append(a + d)

    matriz_transformada = transponer(columnas_transformadas)

    N = len(matriz)
    M = len(matriz[0])
    mitad_N = N // 2
    mitad_M = M // 2

    cA = [f[:mitad_M] for f in matriz_transformada[:mitad_N]]
    cH = [f[mitad_M:] for f in matriz_transformada[:mitad_N]]
    cV = [f[:mitad_M] for f in matriz_transformada[mitad_N:]]
    cD = [f[mitad_M:] for f in matriz_transformada[mitad_N:]]

    return cA, (cH, cV, cD)


def reconstruccion_haar_2d(cA, detalles, h, g):
    """
    Fundamento en la tesis: Sección 5.5 (pág. 94).
    """
    cH, cV, cD = detalles

    mitad_izq = [cA[i] + cH[i] for i in range(len(cA))]
    mitad_der = [cV[i] + cD[i] for i in range(len(cV))]
    matriz_transformada = mitad_izq + mitad_der

    columnas = transponer(matriz_transformada)
    columnas_reconstruidas = []
    for col in columnas:
        mitad = len(col) // 2
        a, d = col[:mitad], col[mitad:]
        columnas_reconstruidas.append(reconstruccion_haar(a, d, h, g))

    filas = transponer(columnas_reconstruidas)
    matriz_reconstruida = []
    for fila in filas:
        mitad = len(fila) // 2
        a, d = fila[:mitad], fila[mitad:]
        matriz_reconstruida.append(reconstruccion_haar(a, d, h, g))

    return matriz_reconstruida


# ==========================================================
# Métodos 2D parametrizables (Haar y Daubechies 2)
# ==========================================================


def precondicionar_mosaico_2d(matriz, parametros):
    filas_pre = [precondicionar_db2_1d(fila, parametros) for fila in matriz]
    cols_pre = [precondicionar_db2_1d(col, parametros) for col in transponer(filas_pre)]
    return transponer(cols_pre)


def poscondicionar_mosaico_2d(matriz, parametros):
    cols_pos = [poscondicionar_db2_1d(col, parametros) for col in transponer(matriz)]
    filas_pos = [poscondicionar_db2_1d(fila, parametros) for fila in transponer(cols_pos)]
    return filas_pos


def descomposicion_1d_segun_familia(senal, familia, parametros):
    if familia == 'haar':
        h, g = parametros
        return descomposicion_haar(senal, h, g)
    elif familia == 'db2':
        return descomposicion_db2_1d(senal, parametros)
    else:
        raise ValueError(
            f"Familia wavelet '{familia}' no contemplada en el marco teórico de la tesis."
        )


def reconstruccion_1d_segun_familia(a, d, familia, parametros):
    if familia == 'haar':
        h, g = parametros
        return reconstruccion_haar(a, d, h, g)
    elif familia == 'db2':
        return reconstruccion_db2_1d(a, d, parametros)
    else:
        raise ValueError(
            f"Familia wavelet '{familia}' no contemplada en el marco teórico de la tesis."
        )


def descomposicion_wavelet_2d(matriz, familia, parametros):
    if familia == 'haar':
        h, g = parametros
        return descomposicion_haar_2d(matriz, h, g)

    filas_transformadas = []
    for fila in matriz:
        a, d = descomposicion_1d_segun_familia(fila, familia, parametros)
        filas_transformadas.append(a + d)

    columnas = transponer(filas_transformadas)
    columnas_transformadas = []
    for col in columnas:
        a, d = descomposicion_1d_segun_familia(col, familia, parametros)
        columnas_transformadas.append(a + d)

    matriz_transformada = transponer(columnas_transformadas)

    N = len(matriz)
    M = len(matriz[0])
    mitad_N = N // 2
    mitad_M = M // 2

    cA = [f[:mitad_M] for f in matriz_transformada[:mitad_N]]
    cH = [f[mitad_M:] for f in matriz_transformada[:mitad_N]]
    cV = [f[:mitad_M] for f in matriz_transformada[mitad_N:]]
    cD = [f[mitad_M:] for f in matriz_transformada[mitad_N:]]

    return cA, (cH, cV, cD)


def reconstruccion_wavelet_2d(cA, detalles, familia, parametros):
    if familia == 'haar':
        h, g = parametros
        return reconstruccion_haar_2d(cA, detalles, h, g)

    cH, cV, cD = detalles
    mitad_izq = [cA[i] + cH[i] for i in range(len(cA))]
    mitad_der = [cV[i] + cD[i] for i in range(len(cV))]
    matriz_transformada = mitad_izq + mitad_der

    columnas = transponer(matriz_transformada)
    columnas_reconstruidas = []
    for col in columnas:
        mitad = len(col) // 2
        a, d = col[:mitad], col[mitad:]
        columnas_reconstruidas.append(
            reconstruccion_1d_segun_familia(a, d, familia, parametros)
        )

    filas = transponer(columnas_reconstruidas)
    matriz_reconstruida = []
    for fila in filas:
        mitad = len(fila) // 2
        a, d = fila[:mitad], fila[mitad:]
        matriz_reconstruida.append(
            reconstruccion_1d_segun_familia(a, d, familia, parametros)
        )

    return matriz_reconstruida


def descomposicion_por_niveles_2d(matriz, nivel, familia, parametros, precondicionar=True):
    """
    Si familia == 'db2' y precondicionar=True, aplica el precondicionamiento
    de extremos de Cohen, Daubechies y Vial (1993, Sección 5, Tabla 5) una única
    vez antes de iniciar las 'nivel' etapas de descomposición.
    """
    if familia == 'db2' and precondicionar:
        aprox = precondicionar_mosaico_2d(matriz, parametros)
    else:
        aprox = matriz

    coeficientes = []
    for _ in range(nivel):
        aprox, detalles = descomposicion_wavelet_2d(aprox, familia, parametros)
        coeficientes.insert(0, detalles)
    coeficientes.insert(0, aprox)
    return coeficientes


def reconstruccion_por_niveles_2d(coef, nivel, familia, parametros, precondicionar=True):
    """
    Itera la reconstrucción 2D desde la escala más gruesa j_0 hasta la escala original
    y, si familia == 'db2' y precondicionar=True, aplica la matriz inversa del
    precondicionamiento en los bordes (Cohen, Daubechies y Vial, 1993, Sección 5).
    """
    aprox = coef[0]
    for i in range(nivel):
        detalles = coef[i + 1]
        aprox = reconstruccion_wavelet_2d(aprox, detalles, familia, parametros)

    if familia == 'db2' and precondicionar:
        aprox = poscondicionar_mosaico_2d(aprox, parametros)

    return aprox
