"""Cifras que solo aparecen en el paper o en el protocolo, no en data/resultados/.

Cada constante dice de dónde sale. Fuente principal: paper_regionalmapem (versión del 15 de noviembre de 2026),
y el protocolo pre-registrado `experiments/protocolo.md` del repositorio Telco_Churn_Entregable.
Lo que sí está en data/ (resultados, ficha del modelo, metadata.json) se lee de ahí y no se repite aquí.
"""

# Sección 3.2 del paper («Regiones») y Algoritmo 1, Fase 2: d = 2 primeras direcciones principales.
# Coincide con el valor por defecto n_pca=2 de src/original_model.py.
D_PCA = 2

# Sección 4.2 del paper: 30 evaluaciones de TPE por modelo y por pliegue externo, «de las que 8 son de arranque aleatorio».
# Las 30 evaluaciones sí están en metadata.json (busqueda.evaluaciones); las 8 aleatorias, no.
TPE_ALEATORIAS = 8

# Sección 4.3 del paper: T1 usa n_test / n_train = 1/4 (Nadeau–Bengio); T2 usa 100 000 permutaciones.
NB_RAZON_TEST_TRAIN = 1 / 4
PERMUTACIONES_T2 = 100_000

# Sección 4.3 del paper: umbral de |δ de Cliff| para un efecto no despreciable (Romano et al., 2006),
# réplicas del bootstrap BCa y región de equivalencia práctica (ROPE) de la prueba bayesiana.
CLIFF_UMBRAL = 0.147
BOOTSTRAP_REPLICAS = 10_000
ROPE = 0.001

# Pre-registro. La fecha de la etiqueta protocolo-v1 está en data/MODEL_CARD.md («protocolo congelado el 2026-11-08»);
# la hora, el commit y el sello no están en data/. Salen del repositorio Telco_Churn_Entregable:
#   - etiqueta Git `protocolo-v1`: commit c411bdcfd, 2026-11-08 16:13 (-05:00)
#   - `experiments/resultados/sello_pre_holdout.json`: huellas SHA-256 de 8 tablas del análisis confirmatorio,
#     fechado 2026-11-10 00:37 (-05:00), antes de evaluar el hold-out (desviación D5 del protocolo).
PROTOCOLO_COMMIT = 'c411bdcfd'
PROTOCOLO_FECHA = '2026-11-08 16:13'
SELLO_FECHA = '2026-11-10 00:37'
SELLO_TABLAS = 8
SELLO_SHA_FAMILIA = 'f3a39f30e5a49fb192e7e0b03e1d9c965bafc5f9065c3449b26f9a7b575b514e'   # familia_resultados.csv antes del hold-out
