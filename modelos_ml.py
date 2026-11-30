"""Sección «Modelos finales» integrada al dash original:  tabla de líderes, predicción en vivo con SHAP, diagnóstico, comparación estadística,
modelo original y ficha del modelo. Solo carga artefactos ya entrenados (artifacts/)."""
import threading
import time
from functools import lru_cache

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import Input, Output, State, callback, ctx, dcc, html, no_update
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, log_loss, roc_auc_score

import codigo
from src import data as a
from src import constantes_paper as CP
from src import modelos as M
from src.i18n import N, T, set_lang
from src.icons import icon
from src.plots import (BASE, GREY, HOT, SEQ, bars_ci, cd_diagram, confusion, gauge, go, highlight, make_subplots, precision_recall, px,
                       reliability, roc, shap_beeswarm, shap_waterfall, style)
from src.ui import (alert, card, cat, chart, config_name, details, dropdown, eyebrow, field, graph, grid, kpi, kpis, label, md, note,
                    page_head, subhead, table, tabs, tt)


BEST_BY_FAMILY = {'knn': 'knn__smote__bayesian_tpe', 'naive_bayes': 'naive_bayes__none__random', 'logistic': 'logistic__smote__grid', 'decision_tree': 'decision_tree__smote__bayesian_tpe',
                  'random_forest': 'random_forest__smote__bayesian_tpe', 'xgboost': 'xgboost__smote__random', 'svm': 'svm__smote__genetic'}
ORIGINAL, MEJOR = 'RegionalMAPEM', 'logistic_splines'
NOMBRES = {**{k: N(v) for k, v in M.NOMBRES.items()}, 'RegionalMAPEM': N('RegionalMAPEM (modelo propio)'),
           'mapem_sin_prior': N('RegionalMAPEM sin prior'), 'mapem_K1': N('Pesos globales (K = 1)'), 'mapem_regiones_duras': N('Regiones duras'),
           'promedio_simple': N('Promedio simple'), 'stacking_logistico': N('Stacking logístico')}
ABLACION = ['mapem_sin_prior', 'mapem_K1', 'mapem_regiones_duras', 'promedio_simple', 'stacking_logistico']
CORTO = {'RegionalMAPEM': 'RegionalMAPEM', 'logistic_splines': 'Splines', 'hist_gb': 'HistGB', 'lightgbm': 'LightGBM', 'catboost': 'CatBoost',
         'xgboost': 'XGBoost', 'random_forest': 'RF', 'logistic': N('Logística'), 'knn': 'KNN', 'naive_bayes': 'NB', 'decision_tree': N('Árbol'), 'svm': 'SVM',
         'mapem_sin_prior': N('Sin prior'), 'mapem_K1': 'K = 1', 'mapem_regiones_duras': N('Duras'), 'promedio_simple': N('Promedio'), 'stacking_logistico': 'Stacking'}
ALFA = .10


def nombre(m): return T(NOMBRES.get(m, m))
def corto(m): return T(CORTO.get(m, m))
def pm(m, s, d=4): return f'{m:.{d}f} ± {s:.{d}f}'


# ---------------------------------------------------------------- contenido de la sección
def contenido(lang):
    """Devuelve la sección completa; la ruta del dash la vuelve a pintar al cambiar el idioma."""
    set_lang(lang)
    precalentar()
    v = a.resultado('veredicto_R3.json')
    return html.Div([
        page_head(T('Modelos finales'), T('Doce modelos finales reentrenados con los 5634 clientes de desarrollo: once benchmarks calibrados y RegionalMAPEM, el modelo propio.'), '06_validacion'),
        kpis(kpi(T('LOG-LOSS DEL MODELO PROPIO'), round(v['log_loss_original'], 5), T('media de 25 evaluaciones'), 'hot', 5),
             kpi(T('MEJOR BENCHMARK'), round(v['log_loss_mejor_benchmark'], 5), T('logística con splines'), '', 5),
             kpi(T('DIFERENCIA'), f"{v['diferencia']:+.5f}", T('no significativa con ninguna prueba')),
             kpi(T('VEREDICTO R3'), T('No superior'), T('empate con el mejor benchmark'))),
        tabs('modelos-tabs', [(T('Tabla de líderes'), leaderboard()), (T('Predicción en vivo'), prediccion()), (T('Diagnóstico'), diagnostico()),
                              (T('Interpretabilidad global'), interpretabilidad()), (T('Comparación estadística'), comparacion()),
                              (T('Modelo original'), original()), (T('Ficha del modelo'), ficha()),
                              (T('Protocolo y validación'), protocolo()), (codigo.t('Código', 'Code'), codigo.contenido())])])


# ---------------------------------------------------------------- tabla de líderes
@lru_cache(maxsize=1)
def lideres():
    r = a.telco('resumen_modelos.csv').set_index('modelo')
    costos = a.resultado('costos_telco.csv').groupby('modelo').seg_pred_por_1000.mean()
    filas = []
    for m in r.index:
        x = r.loc[m]
        meta = M.metadata(m) if m in M.MODELOS else None
        filas.append({'id': m, 'tipo': 'original' if m == ORIGINAL else 'ablacion' if m in ABLACION else 'benchmark',
                      'll': x.log_loss_media, 'll_de': x.log_loss_de, 'lo': x.log_loss_ic_bajo, 'hi': x.log_loss_ic_alto,
                      'f1': x.f1_media, 'f1_de': x.f1_de, 'auc': x.auc_media, 'auc_de': x.auc_de, 'brier': x.brier_media, 'ece': x.ece_media,
                      'hold': meta['metricas_externas']['holdout']['log_loss'] if meta else np.nan,
                      'ms': meta['costo']['ms_por_cliente_lote_200'] if meta else np.nan,
                      'ms_val': costos.get(m, np.nan), 'mb': meta['costo']['tamano_mb'] if meta else np.nan})
    return pd.DataFrame(filas).sort_values('ll').reset_index(drop=True)


def tabla_lideres(incluir_ablacion=False):
    d = lideres()
    if not incluir_ablacion: d = d[d.tipo != 'ablacion']
    d = d.assign(pos=range(1, len(d) + 1))
    t = pd.DataFrame({'#': d.pos, T('Modelo'): d.id.map(nombre), T('Tipo'): d.tipo.map({'original': T('Modelo propio'), 'benchmark': 'Benchmark', 'ablacion': T('Ablación o combinador')}),
                      T('Balanceo'): T('Ninguno'), T('Optimizador'): 'TPE · 30', T('Calibración'): 'Platt',
                      T('Log-loss (media ± DE)'): [pm(m, s) for m, s in zip(d.ll, d.ll_de)], T('Log-loss'): d.ll.round(5),
                      T('IC 95 % log-loss'): [f'[{lo:.4f}, {hi:.4f}]' for lo, hi in zip(d.lo, d.hi)],
                      T('F1 (media ± DE)'): [pm(m, s, 3) for m, s in zip(d.f1, d.f1_de)], 'F1': d.f1.round(4),
                      T('AUC (media ± DE)'): [pm(m, s, 3) for m, s in zip(d.auc, d.auc_de)], 'AUC': d.auc.round(4),
                      'Brier': d.brier.round(4), 'ECE': d.ece.round(4), T('Log-loss hold-out'): d.hold.round(4),
                      T('ms por cliente'): d.ms.round(3), T('Tamaño (MB)'): d.mb.round(3)})
    return table(t, id='tabla-lideres', page_size=17, filter_action='native', decimals=5,
                 style_data_conditional=[{'if': {'filter_query': '{%s} = "%s"' % (T('Modelo'), nombre(ORIGINAL))}, 'color': HOT, 'fontWeight': '600'}],
                 tooltip_header={T('IC 95 % log-loss'): T('Intervalo t sobre las 25 evaluaciones externas'), T('ms por cliente'): T('Predicción de un lote de 200 clientes, en milisegundos por cliente')})


def leaderboard():
    d = lideres(); d = d[d.tipo != 'ablacion']
    f = bars_ci([nombre(m) for m in d.id], d.ll, d.lo, d.hi, nombre(ORIGINAL), T('Log-loss medio externo (menor es mejor) · IC 95 %'))
    e2 = a.SUMMARY.set_index('experiment_id').loc[list(BEST_BY_FAMILY.values())].reset_index().sort_values('f1_positive_mean', ascending=False)
    rangos = pd.read_csv(a.DATA / 'estadistica' / 'rangos_medios.csv').set_index('experiment_id').mean_rank
    import json
    cd = json.loads((a.DATA / 'estadistica' / 'nemenyi_estado.json').read_text(encoding='utf-8'))['critical_difference']
    mejor = rangos.min()
    tb = pd.DataFrame({T('Familia'): e2.model.map(lambda m: T(a.MODELS[m])), T('Balanceo'): e2.balance.map(lambda b: T(a.BALANCES[b])), T('Optimizador'): e2.optimizer.map(lambda o: T(a.OPTIMIZERS[o])),
                       T('F1 (media ± DE)'): [pm(m, s, 3) for m, s in zip(e2.f1_positive_mean, e2.f1_positive_std)],
                       T('AUC (media ± DE)'): [pm(m, s, 3) for m, s in zip(e2.roc_auc_mean, e2.roc_auc_std)],
                       T('Rango medio Friedman'): e2.experiment_id.map(rangos).round(1),
                       T('Finalista Nemenyi'): [T('Sí') if rangos[e] - mejor <= cd else 'No' for e in e2.experiment_id],
                       T('Motivo'): [T('Mejor combinación global') if i == 0 else T('Mayor F1 medio externo de su familia') for i in range(len(e2))]})
    return [note(T('Cómo se eligieron'), T('Cada benchmark se optimizó con TPE (30 evaluaciones por pliegue externo) minimizando el log-loss del pipeline calibrado con Platt, sin remuestreo. '
                                         'La tabla resume las 25 evaluaciones externas (5 repeticiones × 5 pliegues); el modelo propio está resaltado. Ordena o filtra cualquier columna.')),
            card(dcc.Checklist([{'label': ' ' + T('Incluir la ablación y los combinadores estándar'), 'value': 'si'}], [], id='lideres-ablacion', className='check'),
                 html.P(T('Marca la casilla para ver los combinadores (pesos globales y stacking), que quedan por encima.'), className='insight'),
                 html.Div(tabla_lideres(), id='lideres-tabla')),
            chart(T('Log-loss externo con su intervalo de confianza'), f, T('Los intervalos de los cinco primeros se solapan casi por completo: RegionalMAPEM (resaltado) y la logística con splines empatan.'), 480, False),
            subhead(T('Mejor combinación de cada modelo base'), T('Selección sobre las 112 configuraciones (7 modelos × 4 balanceos × 4 optimizadores), por F1 medio externo.')),
            card(table(tb, page_size=7), html.P(T('Finalista Nemenyi: su rango medio está a menos de una diferencia crítica ({cd}) del mejor. Las siete mejores combinaciones quedan dentro del grupo de no rechazo.').format(cd=f'{cd:.1f}'), className='insight'),
                 html.P(T('Los modelos de la predicción en vivo son versiones re-optimizadas sin balanceo, con el log-loss como criterio; por eso no coinciden con estas combinaciones, que se muestran como referencia de la comparación previa.'), className='muted'))]


@callback(Output('lideres-tabla', 'children'), Input('lideres-ablacion', 'value'), State('lang', 'data'), prevent_initial_call=True)
def cambiar_lideres(v, lang='es'):
    set_lang(lang)
    return tabla_lideres(bool(v))


# ---------------------------------------------------------------- predicción en vivo
DEMO = '0365-GXEZS'          # cliente del hold-out para la sustentación: RegionalMAPEM ≈ 35 %, alerta con el umbral F1 y conjunto conforme con las dos clases
_PRECALENTADO, _LISTO = threading.Event(), threading.Event()


def cliente_demo():
    """Fila (índice de RAW) del cliente de demostración; si no estuviera en el hold-out, el cuarto cliente, como antes."""
    i = a.RAW.index[a.RAW.customerID == DEMO]
    return int(i[0]) if len(i) and int(i[0]) in set(a.TEST_IDS) else int(a.TEST_IDS[3])


def precalentar():
    """La primera vez que se pinta la sección, calcula en segundo plano la predicción y el SHAP del cliente de demostración
    (carga los artefactos y llena la caché de `explicar`), para que la pestaña no tarde durante la sustentación. Nunca al importar."""
    if _PRECALENTADO.is_set() or len(M.disponibles()) < len(M.MODELOS): return
    _PRECALENTADO.set()

    def tarea():
        try:
            X = M.validar(dict(zip(M.ENTRADA, cargar_cliente(cliente_demo())[:-1])))
            M.predecir(ORIGINAL, X); explicar(ORIGINAL, tuple(X.iloc[0].items()))
            lideres(); shap_largo(); a.predicciones_finales()          # tablas que usan las demás pestañas
        except Exception:            # el precálculo es una optimización: si falla, la predicción se calcula al pedirla
            pass
        finally:
            _LISTO.set()
    threading.Thread(target=tarea, daemon=True).start()


def estado_precalentado():
    """Para el bot de la sustentación (/calentar): si el precálculo ya arrancó y si ya terminó."""
    return {'iniciado': _PRECALENTADO.is_set(), 'listo': _LISTO.is_set()}


def cobertura_conforme_validacion(modelo, nominal=.90):
    """Cobertura empírica en la validación anidada: promedio de los 5 pliegues externos de la repetición 0 (conforme.csv, versión condicionada por clase)."""
    c = a.resultado('conforme.csv')
    return float(c[(c.modelo == modelo) & np.isclose(c.nominal, nominal)].cobertura.mean())


@lru_cache(maxsize=1)
def holdout_raw():
    return a.RAW.loc[a.TEST_IDS]


@lru_cache(maxsize=None)
def conforme(modelo):
    """Umbral conforme al 90 % con las predicciones externas de la validación (5634) y su cobertura en el hold-out."""
    P = a.predicciones_finales()
    v, h = P[P.evaluacion == 'validacion_r0'], P[P.evaluacion == 'holdout']
    s = np.where(v.y == 1, 1 - v[modelo], v[modelo])
    n = len(s); q = float(np.quantile(s, min(1, np.ceil((n + 1) * (1 - ALFA)) / n), method='higher'))
    incluye1, incluye0 = 1 - h[modelo] <= q, h[modelo] <= q
    cubre = np.where(h.y == 1, incluye1, incluye0)
    return q, float(cubre.mean()), float((incluye1.astype(int) + incluye0.astype(int)).mean())


def control(c):
    e = M.esquema()[c]
    if e['tipo'] == 'categórica':
        return dcc.Dropdown([{'label': cat(v), 'value': v} for v in e['categorias']], None, id='in-' + c, clearable=False)
    if c == 'SeniorCitizen':
        return dcc.Dropdown([{'label': cat(0), 'value': 0}, {'label': cat(1), 'value': 1}], None, id='in-' + c, clearable=False)
    paso = 1 if c == 'tenure' else .01
    return dcc.Input(id='in-' + c, type='number', min=e['min'], max=e['max'], step=paso, debounce=True, className='num-input',
                     placeholder=f"{e['min']:g} – {e['max']:g}")


GRUPOS_FORM = [(N('Cuenta'), ['tenure', 'Contract', 'PaymentMethod', 'PaperlessBilling', 'MonthlyCharges', 'TotalCharges']),
               (N('Servicios'), ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']),
               (N('Demografía'), ['gender', 'SeniorCitizen', 'Partner', 'Dependents'])]


def prediccion():
    if len(M.disponibles()) < len(M.MODELOS):
        return [alert(T('Faltan artefactos'), T('No se encontraron todos los modelos en artifacts/. Ejecuta scripts/construir_artefactos.py; el tablero no entrena modelos.'), 'danger')]
    h = holdout_raw()
    ejemplos = [{'label': f'{cid} · {T("abandonó") if t else T("permaneció")}', 'value': int(i)} for i, cid, t in zip(h.index, h.customerID, h.target)]
    form = html.Div([html.Div([html.H4(T(g)), dbc.Row([dbc.Col(field(label(c) + f' · {c}', control(c)), xs=12, md=6, xl=4) for c in cs], className='g-3')], className='form-group') for g, cs in GRUPOS_FORM])
    return [html.Div([
        card(html.Div([field(T('Modelo'), dropdown('pred-modelo', M.MODELOS, ORIGINAL, {m: nombre(m) for m in M.MODELOS})),
                       field(T('Cargar un cliente del hold-out'), dcc.Dropdown(ejemplos, cliente_demo(), id='pred-ejemplo', clearable=False)),
                       html.Button([icon('shuffle'), T('Cliente al azar')], id='pred-azar', className='btn ghost', n_clicks=0)], className='controls'),
             html.P(T('El formulario se genera con el esquema de entrada guardado en metadata.json: tipos, categorías válidas y rangos observados en el desarrollo. Puedes editar cualquier campo.'), className='muted'),
             form,
             html.Div([field(T('Umbral de alerta'), dcc.RadioItems([{'label': ' ' + T('El que maximiza el F1 en validación'), 'value': 'f1'}, {'label': ' ' + T('Personalizado'), 'value': 'custom'}],
                                                                  'f1', id='pred-umbral-modo', inline=True, className='radio-row')),
                       field(T('Valor del umbral personalizado'), dcc.Slider(.05, .95, .01, value=.5, marks={.1: '0.10', .3: '0.30', .5: '0.50', .7: '0.70', .9: '0.90'}, id='pred-umbral', tooltip={'placement': 'bottom'}))],
                      className='controls'),
             html.P(T('Bajar el umbral detecta más clientes en riesgo pero dispara más falsas alertas. Elegirlo bien requiere conocer el costo de cada contacto y de cada cliente perdido.'), className='muted'),
             html.Div([html.Button([icon('target'), T('Predecir')], id='pred-boton', className='btn primary', n_clicks=0),
                       html.Small(T('La explicación SHAP tarda unos segundos para RegionalMAPEM: combina a 11 modelos.'), className='muted')], className='export-row'),
             cls='controls-card'),
        dcc.Store(id='pred-cargado'), dcc.Loading(html.Div(id='pred-salida'), type='dot', color=BASE)], className='pred-layout'),
        note(T('Qué muestra la predicción'), T('Probabilidad calibrada de abandono, la decisión con el umbral que maximiza el F1 en la validación, el conjunto conforme al 90 % y la explicación SHAP local. '
                                               'Es una herramienta de apoyo: no reemplaza la revisión humana antes de actuar sobre un cliente.'))]


@callback(*[Output('in-' + c, 'value') for c in M.ENTRADA], Output('pred-cargado', 'data'), Input('pred-ejemplo', 'value'))
def cargar_cliente(row):
    """Llena el formulario con un cliente real; la predicción se recalcula después (pred-cargado)."""
    c = a.RAW.loc[row]
    return [int(c[k]) if k in ('tenure', 'SeniorCitizen') else (None if pd.isna(c[k]) else float(c[k])) if k in ('MonthlyCharges', 'TotalCharges') else c[k] for k in M.ENTRADA] + [int(row)]


@callback(Output('pred-ejemplo', 'value'), Input('pred-azar', 'n_clicks'), prevent_initial_call=True)
def cliente_azar(n): return int(np.random.default_rng(n).choice(a.TEST_IDS))


@lru_cache(maxsize=256)
def explicar(modelo, fila):
    X = pd.DataFrame([dict(fila)], columns=M.ENTRADA)
    t0 = time.perf_counter()
    v, base = M.shap_local(modelo, X)
    return v, base, time.perf_counter() - t0


@callback(Output('pred-salida', 'children'), Input('pred-boton', 'n_clicks'), Input('pred-modelo', 'value'), Input('pred-cargado', 'data'), Input('pred-umbral-modo', 'value'), Input('pred-umbral', 'value'), *[State('in-' + c, 'value') for c in M.ENTRADA], State('lang', 'data'))
def predecir(_, modelo, _cargado, modo, umbral, *args):
    *valores, lang = args
    set_lang(lang)
    entrada = dict(zip(M.ENTRADA, valores))
    if entrada['tenure'] == 0 and entrada.get('TotalCharges') is None: entrada['TotalCharges'] = 0.0
    try:
        X = M.validar(entrada)
    except M.EntradaInvalida as e:
        return alert(T('Revisa los datos del cliente'), str(e), 'warning')
    try:
        p = float(M.predecir(modelo, X)[0])
        v, base, seg = explicar(modelo, tuple(X.iloc[0].items()))
    except Exception as e:                       # un error del modelo no debe detener la aplicación
        return alert(T('No se pudo calcular la predicción'), f'{type(e).__name__}: {e}', 'danger')
    meta = M.metadata(modelo)
    u = float(umbral if modo == 'custom' and umbral is not None else meta['umbral_f1']); q, cob, tam = conforme(modelo)
    conjunto = [T('Abandona')] * (1 - p <= q) + [T('Permanece')] * (p <= q)
    nivel = HOT if p >= u else BASE
    fw = shap_waterfall(v, base, lambda c: f'{label(c)} = {cat(X.iloc[0][c]) if isinstance(X.iloc[0][c], str) else X.iloc[0][c]}')
    out = [kpis(kpi(T('PROBABILIDAD DE ABANDONO'), round(p * 100, 1), nombre(modelo), 'hot' if p >= u else '', 1, ' %'),
                kpi(T('DECISIÓN'), T('Alerta de retención') if p >= u else T('Sin alerta'), (T('umbral personalizado = {u}') if modo == 'custom' else T('umbral F1 = {u}')).format(u=f'{u:.3f}')),
                kpi(T('CONJUNTO CONFORME 90 %'), ' + '.join(conjunto) if conjunto else '∅', T('cobertura en hold-out: {c}').format(c=f'{cob:.1%}')),
                kpi(T('SHAP CALCULADO EN'), f'{seg:.1f} s', T('{n} clientes de referencia').format(n=M.SHAP_FONDO))),
           grid(card(html.H3(T('Probabilidad predicha'), className='chart-title'), graph(gauge(p, nombre(modelo), nivel), 260, False, {'l': 34, 'r': 34, 't': 50, 'b': 10}),
                     html.P(T('La aguja es la probabilidad calibrada. Con el umbral de alerta ({u}), este cliente {d}.').format(u=f'{u:.2f}', d=T('recibe una alerta') if p >= u else T('no recibe alerta')), className='insight')),
                card(html.H3(T('Incertidumbre: predicción conforme'), className='chart-title'),
                     html.P(T('Con cobertura nominal del 90 %, el conjunto de predicción contiene las clases cuya puntuación de no conformidad no supera q = {q}. '
                              'En el hold-out, estos conjuntos contienen la clase real en el {c} de los clientes, con {t} clases en promedio.').format(q=f'{q:.3f}', c=f'{cob:.1%}', t=f'{tam:.2f}')),
                     html.P(T('Un conjunto con las dos clases significa que el modelo no tiene certeza suficiente sobre este cliente.') if len(conjunto) == 2 else
                            T('Un conjunto con una sola clase indica una predicción con la confianza requerida.'), className='insight'),
                     html.P(T('Dos cifras de cobertura: validación anidada {v} (promedio de los 5 pliegues externos de la repetición 0, conforme.csv) y hold-out del modelo final {h}. '
                              'Versión simplificada: aquí se usa un solo umbral q para las dos clases; el paper describe una versión condicionada por clase.').format(
                         v=f'{cobertura_conforme_validacion(modelo):.3f}', h=f'{cob:.1%}'), className='muted'))),
           chart(T('Explicación SHAP local'), fw, T('Cada barra es lo que una variable mueve la probabilidad desde la media de referencia ({b}) hasta la de este cliente ({p}). Resaltado: empuja hacia el abandono.').format(b=f'{base:.3f}', p=f'{p:.3f}'), 460, False)]
    if modelo == ORIGINAL:
        ens = M.cargar()[ORIGINAL]
        R = ens.regiones(X)[0]; W = R @ ens.combinador.weights_
        s = pd.Series(W, index=M.BENCHMARKS).sort_values()
        fp = go.Figure(go.Bar(x=s.values, y=[corto(m) for m in s.index], orientation='h', marker_color=highlight(s.values), text=[f'{x:.2f}' for x in s.values], textposition='outside'))
        fp.update_xaxes(title=T('Peso efectivo del experto para este cliente'), range=[0, max(.5, s.max() * 1.25)])
        out.append(chart(T('Pesos de los expertos para este cliente'), fp, T('Pertenencia a las {k} regiones: {r}. Los pesos efectivos son la mezcla de los pesos de cada región; el experto con más peso está resaltado.').format(
            k=len(R), r=', '.join(f'{x:.0%}' for x in R)), 360, False))
    return html.Div(out)


# ---------------------------------------------------------------- diagnóstico
def prevalencia_y_logloss_base():
    """Prevalencia de y_train y el log-loss de un modelo que siempre predice esa prevalencia."""
    p = float(a.RAW.loc[a.TRAIN_IDS].target.mean())
    return p, float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


METRICAS = [('Log-loss', N('Castiga las probabilidades seguras y equivocadas; es la métrica principal porque evalúa la probabilidad entera.'), N('Cuando la probabilidad se usa como tal (priorizar, estimar pérdidas).')),
            ('Brier', N('Error cuadrático medio de la probabilidad; menos sensible que el log-loss a los errores extremos.'), N('Para comparar calibración y precisión en una escala acotada entre 0 y 1.')),
            ('AUC', N('Probabilidad de que un cliente que se va reciba más riesgo que uno que se queda.'), N('Cuando importa ordenar por riesgo, sin fijar umbral.')),
            ('F1', N('Media armónica de precisión y exhaustividad con un umbral fijado en validación.'), N('Cuando hay que decidir a quién contactar; depende del umbral.')),
            ('ECE', N('Diferencia media entre probabilidad predicha y frecuencia observada, en 10 intervalos.'), N('Para saber si un 30 % predicho significa de verdad 30 %.'))]


def tarjeta_metricas():
    p, ll = prevalencia_y_logloss_base()
    t = pd.DataFrame({T('Métrica'): [m for m, _, _ in METRICAS], T('Qué mide'): [T(x) for _, x, _ in METRICAS], T('Cuándo importa'): [T(x) for _, _, x in METRICAS]})
    return card(html.H3(T('Las métricas'), className='chart-title'), table(t, page_size=5, wrap=True),
                html.P(T('Referencia: un modelo que siempre predice la prevalencia del desarrollo ({p}) tiene log-loss ≈ {ll}. RegionalMAPEM baja a {m}.').format(
                    p=f'{p:.1%}', ll=f'{ll:.3f}', m=f"{a.resultado('veredicto_R3.json')['log_loss_original']:.3f}"), className='insight'))


def diagnostico():
    return [tarjeta_metricas(),
            card(html.Div([field(T('Modelo'), dropdown('diag-modelo', M.MODELOS, ORIGINAL, {m: nombre(m) for m in M.MODELOS})),
                           field(T('Evaluación'), dcc.RadioItems([{'label': ' ' + T('Validación anidada (repetición 0, 5634 clientes)'), 'value': 'validacion_r0'},
                                                                   {'label': ' ' + T('Hold-out (1409 clientes, una sola vez)'), 'value': 'holdout'}], 'validacion_r0', id='diag-eval', className='radio'))],
                          className='controls'), cls='controls-card'),
            dcc.Loading(html.Div(id='diag-salida'), type='dot', color=BASE)]


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(np.mean(idx == b) * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if np.any(idx == b)))


@callback(Output('diag-salida', 'children'), Input('diag-modelo', 'value'), Input('diag-eval', 'value'), State('lang', 'data'))
def diagnostico_salida(modelo, evaluacion, lang='es'):
    set_lang(lang)
    P = a.predicciones_finales(); d = P[P.evaluacion == evaluacion]
    U = a.resultado('umbrales.csv')
    u = d.pliegue.map(lambda f: U.loc[f'{evaluacion}_{f}', f'u_{modelo}']).to_numpy()
    y, p = d.y.to_numpy(), np.clip(d[modelo].to_numpy(), 1e-6, 1 - 1e-6)
    pred = (p >= u).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fcm = px.imshow(cm, x=[T('Predice permanencia'), T('Predice abandono')], y=[T('Permanece'), T('Abandona')], text_auto=True, color_continuous_scale=SEQ, aspect='auto')
    fcm.update_coloraxes(showscale=False); fcm.update_traces(textfont_size=17)
    fuente = T('5 pliegues externos de la repetición 0; cada pliegue usa su propio umbral') if evaluacion == 'validacion_r0' else T('hold-out, modelo final entrenado con los 5634 clientes')
    origen = T('repetición 0, predicciones agrupadas') if evaluacion == 'validacion_r0' else T('hold-out')
    tn, fp_, fn, tp = cm.ravel()
    r = a.telco('resumen_modelos.csv').set_index('modelo').loc[modelo]
    return html.Div([eyebrow(nombre(modelo) + ' · ' + fuente),
                     kpis(kpi('LOG-LOSS', round(log_loss(y, p), 4), origen, 'hot', 4), kpi('F1', round(f1_score(y, pred), 3), T('umbral que maximiza F1 en validación'), '', 3),
                          kpi('AUC', round(roc_auc_score(y, p), 3), '', '', 3), kpi('BRIER', round(brier_score_loss(y, p), 4), T('ECE ({o}) = {e}').format(o=origen, e=f'{ece(y, p):.3f}'), '', 4)),
                     html.P(T('Para comparar con el encabezado y la tabla de líderes: media de 25 evaluaciones, log-loss = {ll} y ECE = {e}. Las cifras de arriba son de {o}, por eso no coinciden exactamente.').format(
                         ll=f'{r.log_loss_media:.4f}', e=f'{r.ece_media:.4f}', o=origen), className='muted'),
                     grid(chart(T('Matriz de confusión'), fcm, T('Detecta {tp} de {n} abandonos con {fp} falsas alertas.').format(tp=tp, n=tp + fn, fp=fp_), 330, False),
                          chart(T('Diagrama de calibración'), reliability(y, p), T('Más cerca de la diagonal = probabilidades mejor calibradas. El tamaño del punto indica cuántos clientes hay en el intervalo.'), 330)),
                     grid(chart(T('Curva ROC'), roc(y, p, f'AUC = {roc_auc_score(y, p):.3f}'), T('Capacidad de ordenar a los clientes por riesgo.'), 330),
                          chart(T('Curva precisión-recall'), precision_recall(y, p, nombre(modelo)), T('La línea gris es la prevalencia del abandono: lo que lograría un modelo sin información.'), 330))])


# ---------------------------------------------------------------- interpretabilidad global
@lru_cache(maxsize=1)
def shap_largo():
    S = a.resultado('shap_global.csv')
    largo = S.melt(id_vars=['modelo', 'row_id', 'base'], value_vars=M.ENTRADA, var_name='variable', value_name='shap')
    X = a.RAW.loc[S.row_id.unique(), M.ENTRADA].copy(); X['TotalCharges'] = X.TotalCharges.fillna(0)
    tasas = a.RAW.loc[a.TRAIN_IDS]
    color = {}
    for c in M.ENTRADA:
        if c in a.NUMERIC:
            color[c] = X[c].rank(pct=True)
        else:
            t = tasas.groupby(c).target.mean(); t = (t - t.min()) / max(t.max() - t.min(), 1e-12)
            color[c] = X[c].map(t)
    C = pd.DataFrame(color)
    largo['color'] = [C.at[r, v] for r, v in zip(largo.row_id, largo.variable)]
    return largo


def interpretabilidad():
    return [card(field(T('Modelo'), dropdown('shap-modelo', M.MODELOS, ORIGINAL, {m: nombre(m) for m in M.MODELOS})), cls='controls-card'),
            html.Div(id='shap-salida'),
            note(T('Explicar no es causar'), T('Las atribuciones describen cómo decide el modelo, no qué provoca el abandono.'))]


@callback(Output('shap-salida', 'children'), Input('shap-modelo', 'value'), State('lang', 'data'))
def shap_salida(modelo, lang='es'):
    set_lang(lang)
    s = shap_largo(); s = s[s.modelo == modelo]
    imp = s.groupby('variable').shap.apply(lambda v: v.abs().mean()).sort_values()
    fb = go.Figure(go.Bar(x=imp.values, y=[label(c) for c in imp.index], orientation='h', marker_color=highlight(imp.values), text=[f'{v:.3f}' for v in imp.values], textposition='outside'))
    fb.update_xaxes(title=T('|SHAP| medio (cambio en la probabilidad de abandono)'))
    top = imp.index[-3:][::-1]
    return grid(chart(T('Resumen SHAP · 150 clientes del hold-out'), shap_beeswarm(s, label), T('Cada punto es un cliente. A la derecha empuja hacia el abandono. Color: valor de la variable (en las categóricas, alto = categoría con más abandono en el desarrollo).'), 560, False),
                chart(T('Importancia media'), fb, T('Las tres variables con más peso son {a}, {b} y {c}.').format(a=label(top[0]), b=label(top[1]), c=label(top[2])), 560, False))


# ---------------------------------------------------------------- comparación estadística
def comparacion():
    fr = a.resultado('friedman_telco.json')
    rangos = fr['rangos']
    f = cd_diagram(rangos, fr['CD'], ORIGINAL, {m: corto(m) for m in rangos})
    fam = a.resultado('familia_resultados.csv')
    t = fam[fam.calculada.astype(bool)].copy()
    vista = pd.DataFrame({T('Bloque'): t.bloque, T('Conjunto'): t.dataset, T('Métrica'): t.metrica, T('Prueba'): t.prueba, T('Rival'): t.modelo_b.map(lambda m: nombre(m) if isinstance(m, str) else m),
                          T('Diferencia media'): t.dif_media, 'p': t.p_crudo, T('p Holm'): t.p_holm, 'Cliff δ': t.cliff, T('Magnitud'): t.magnitud,
                          T('Pliegues que gana'): t.pliegues_gana.astype('Int64').astype(str) + '/' + t.n_pliegues.astype('Int64').astype(str)})
    rechazos = int((t.p_holm < .05).sum())
    return [kpis(kpi('FRIEDMAN F_F', round(fr['F_F'], 1), f"p = {fr['p']:.1e}", '', 1), kpi(T('MODELOS · BLOQUES'), f"{fr['k']} · {fr['N']}", T('modelos × evaluaciones externas')),
                 kpi(T('DIFERENCIA CRÍTICA'), round(fr['CD'], 2), 'Nemenyi, α = 0.05', '', 2), kpi(T('CONTRASTES CON HOLM'), len(t), T('{r} rechazan H0').format(r=rechazos))),
            chart(T('Diagrama de diferencia crítica · Telco, log-loss'), f, T('Rango medio de cada modelo en las 25 evaluaciones externas (1 = mejor). Las barras azules unen modelos que Nemenyi no distingue; '
                                                                             'RegionalMAPEM (resaltado) comparte grupo con la logística con splines, LightGBM, HistGradientBoosting y su propia ablación.'), 520, False),
            *pruebas_en_palabras(t),
            card(html.H3(T('Familia confirmatoria de contrastes'), className='chart-title'),
                 html.P(T('Las 223 comparaciones pre-registradas del modelo propio contra cada rival, con p ajustado por Holm sobre toda la familia. Filtra por bloque, prueba o rival.'), className='muted'),
                 html.Div([html.Span(T('Filtro rápido:'), className='muted')] + [html.Button(T(x), id={'type': 'familia-filtro', 'rival': k}, className='btn ghost small', n_clicks=0)
                                                                                  for k, x in FILTROS_RIVAL], className='export-row filtro-rapido'),
                 html.Div(id='familia-nota'),
                 table(vista, id='tabla-familia', page_size=12, filter_action='native', decimals=5),
                 html.P(T('Contra la logística con splines en Telco: p Holm = 1 en las tres pruebas y δ de Cliff = −0,008, muy por debajo del umbral de 0,147.'), className='insight'))]


BLOQUES = {'A1_principal_benchmarks': N('A1 · T1, T2 y T4 frente a los 11 benchmarks'), 'A2_principal_ablacion': N('A2 · ablación'),
           'A3_principal_friedman': N('A3 · Friedman y Nemenyi'), 'B_principal_secundarias': N('B · F1 y AUC'), 'C_holdout': N('C · hold-out'),
           'D_adicionales': N('D · tres conjuntos adicionales'), 'E_entre_conjuntos': N('E · entre conjuntos')}
FILTROS_RIVAL = [('logistic_splines', N('Frente a splines')), ('hist_gb', N('Frente a HistGB')), ('logistic', N('Frente a la logística')), ('', N('Ver todas'))]
PRUEBAS = [('T1', N('t corregida de Nadeau–Bengio'), N('Diferencias por pliegue aproximadamente normales; la varianza se infla con 1/25 + 1/4 porque los pliegues comparten clientes.'),
            N('¿La diferencia media de log-loss es distinta de cero?')),
           ('T2', N('Permutación pareada de signos (100 000 permutaciones)'), N('Solo que, bajo H0, el signo de cada diferencia por cliente es intercambiable.'),
            N('¿Las pérdidas por cliente difieren más de lo que daría el azar?')),
           ('T3', N('Friedman con Iman–Davenport y Nemenyi'), N('Rangos de los modelos en cada uno de los 25 pliegues, tratados como bloques.'),
            N('¿Algún modelo difiere en rango medio? Nemenyi dice cuáles, con la diferencia crítica.')),
           ('T4', N('Wilcoxon de rangos con signo'), N('Diferencias por pliegue simétricas alrededor de la mediana; no exige normalidad.'),
            N('¿La mediana de las diferencias por pliegue es distinta de cero?'))]


def composicion_familia(t):
    """Contrastes y rechazos tras Holm por bloque, calculados con familia_resultados.csv."""
    c = t.groupby('bloque').agg(n=('id', 'size'), rechazan=('p_holm', lambda p: int((p < .05).sum())))
    return c.reindex([b for b in BLOQUES if b in c.index])


def pruebas_en_palabras(t):
    n = len(t); c = composicion_familia(t)
    pruebas = pd.DataFrame({T('Prueba'): [f'{k} · {T(nom)}' for k, nom, _, _ in PRUEBAS], T('Qué supone'): [T(x) for _, _, x, _ in PRUEBAS], T('Qué responde'): [T(x) for _, _, _, x in PRUEBAS]})
    comp = pd.DataFrame({T('Bloque'): [T(BLOQUES[b]) for b in c.index], T('Contrastes'): c.n.values, T('Rechazan tras Holm'): c.rechazan.values})
    comp.loc[len(comp)] = [T('Total'), int(c.n.sum()), int(c.rechazan.sum())]
    return [card(html.H3(T('Las cuatro pruebas'), className='chart-title'), table(pruebas, page_size=4, wrap=True),
                 html.P(T('Las cuatro se aplican sobre los mismos 25 pliegues externos (T2, sobre las pérdidas por cliente). En el hold-out se usan permutación, McNemar y DeLong.'), className='insight')),
            grid(card(html.H3(T('Tamaños de efecto'), className='chart-title'),
                      html.Ul([html.Li(T(x).format(u=f'{CP.CLIFF_UMBRAL:.3f}', b=f'{CP.BOOTSTRAP_REPLICAS:,}', r=f'{CP.ROPE:.3f}')) for x in [
                          N('δ de Cliff: probabilidad de que un pliegue del modelo propio gane menos la de que pierda; |δ| < {u} es despreciable.'),
                          N('dz de Cohen: diferencia media pareada dividida entre su desviación estándar.'),
                          N('IC bootstrap BCa del 95 % ({b} réplicas) para la diferencia media.'),
                          N('Región de equivalencia (ROPE) de ±{r} en log-loss: diferencias menores se consideran prácticamente iguales.')]]),
                      html.P(T('Significancia y tamaño del efecto se leen juntos: un p pequeño con δ despreciable no es una diferencia que importe.'), className='insight')),
                 card(html.H3(T('Holm en tres pasos'), className='chart-title'),
                      html.Ol([html.Li(T('Ordenar los {n} valores p de menor a mayor.').format(n=n)),
                               html.Li(T('Comparar el menor con 0,05/{n} ≈ {u}; el siguiente con 0,05/{n1}, y así sucesivamente.').format(n=n, n1=n - 1, u=f'{.05 / n:.1e}')),
                               html.Li(T('Detenerse en el primer p que no pasa: ese y todos los siguientes no rechazan.'))]),
                      table(comp, page_size=len(comp)),
                      html.P(T('{r} de {n} contrastes rechazan H0 tras Holm, ninguno contra la logística con splines en Telco.').format(r=int(c.rechazan.sum()), n=n), className='insight')))]


def p_histgb_telco():
    """Wilcoxon (T4) frente a HistGB en Telco, log-loss: p crudo y p Holm de familia_resultados.csv."""
    t = a.resultado('familia_resultados.csv')
    h = t[(t.modelo_b == 'hist_gb') & (t.dataset == 'telco') & (t.metrica == 'log_loss') & (t.prueba == 'T4')].iloc[0]
    return float(h.p_crudo), float(h.p_holm)


@callback(Output('tabla-familia', 'filter_query'), Output('familia-nota', 'children'), Input({'type': 'familia-filtro', 'rival': dash.ALL}, 'n_clicks'), State('lang', 'data'), prevent_initial_call=True)
def filtrar_familia(_, lang='es'):
    set_lang(lang)
    rival = ctx.triggered_id['rival'] if ctx.triggered_id else ''
    if not rival: return '', None
    nota = None
    if rival == 'hist_gb':
        p, ph = p_histgb_telco()
        nota = note(T('Evidencia débil, no diferencia demostrada'), T('Frente a HistGB en Telco, el Wilcoxon crudo es bajo (p = {p}), pero tras Holm sube a {ph}: no sobrevive a la corrección.').format(
            p=f'{p:.3f}', ph=f'{ph:.3f}'), 'amber')
    return '{%s} = "%s"' % (T('Rival'), nombre(rival)), nota


# ---------------------------------------------------------------- modelo original
PSEUDO = '''```text
Entrada: X (n × p), y, OOF[n × 11] de los expertos calibrados, K, c, covarianza
1. Z  ← cuantiles normales de las columnas continuas de X → 2 componentes principales
2. r  ← responsabilidades de un GMM con K componentes sobre Z (EM propio, 3 inicios)
3. g  ← pesos globales: EM con K = 1 y sin prior
4. α_k ← 1 + c · g                           (prior Dirichlet hacia lo global)
5. π_k ← 1/11 para cada región k
6. repetir hasta que el cambio relativo de F sea ≤ 1e-9:
       E: q_ikm ∝ r_ik · π_km · L_im          (L_im = verosimilitud del experto m)
       M: π_km ∝ Σ_i q_ikm + α_km − 1
7. predecir: p(x) = Σ_k r_k(x) Σ_m π_km p_m(x)
```'''


# ---------------------------------------------------------------- teoría del modelo original (turnos T2 y T3)
ECUACIONES = [('(2)', r'\hat p(y=1\mid x)=\sum_{k=1}^{K} r_k(x)\sum_{m=1}^{M}\pi_{km}\,p_m(x)', N('Predicción: mezcla de los expertos con los pesos de cada región, ponderada por la pertenencia del cliente.')),
              ('(3)', r'\begin{aligned}F(\pi)&=\sum_{i}\log\Big(\sum_{k}\sum_{m} r_{ik}\,\pi_{km}\,\ell_{im}\Big)+\sum_{k,m}(\alpha_{km}-1)\log\pi_{km}\ \alpha_{km}&=1+c\,g_m\end{aligned}',
               N('Objetivo: log-verosimilitud de los clientes más el log-prior de Dirichlet que encoge los pesos hacia los globales.')),
              ('(4)', r"q_{ikm}=\frac{r_{ik}\,\pi_{km}\,\ell_{im}}{\sum_{k',m'} r_{ik'}\,\pi_{k'm'}\,\ell_{im'}}", N('Paso E: cuánto explica cada par (región, experto) al cliente i.')),
              ('(5)', r"\pi_{km}=\frac{\sum_i q_{ikm}+\alpha_{km}-1}{\sum_i\sum_{m'} q_{ikm'}+\sum_{m'}(\alpha_{km'}-1)}", N('Paso M: forma cerrada; el prior suma α − 1 «clientes ficticios» a cada experto.'))]
SIMBOLOS = [(r'p_m(x)', N('probabilidad calibrada de abandono del experto m (fuera de pliegue en el ajuste)')),
            (r'\ell_{im}=p_m(x_i)^{y_i}(1-p_m(x_i))^{1-y_i}', N('verosimilitud del experto m en el cliente i')),
            (r'r_{ik}', N('pertenencia suave del cliente i a la región k; suma 1 sobre k')),
            (r'\pi_{km}', N('peso del experto m en la región k; suma 1 sobre m')),
            (r'g', N('pesos globales: el mismo EM con K = 1 y sin prior')),
            (r'c', N('fuerza del prior; α = 1 + c·g')),
            (r'q_{ikm}', N('responsabilidad del par (región k, experto m) en el cliente i')),
            (r'F(\pi)', N('log-posterior de los pesos, la que maximiza el EM'))]
# Ejemplo mínimo del prior: 2 expertos (A, B), 2 clientes, una región, un paso EM desde (0,5; 0,5).
PRIOR_P = np.array([[.8, .4], [.3, .6]]); PRIOR_Y = np.array([1, 0]); PRIOR_PI0 = np.array([.5, .5]); PRIOR_G = np.array([.5, .5])


def prior_ejemplo(c, p=PRIOR_P, y=PRIOR_Y, pi0=PRIOR_PI0, g=PRIOR_G):
    """Pesos tras un paso EM con una sola región: Ec. (4) y luego Ec. (5) con α = 1 + c·g."""
    l = np.where(y[:, None] == 1, p, 1 - p)                       # ℓ_im
    q = pi0 * l / (pi0 * l).sum(1, keepdims=True)                  # Ec. (4), con r_ik = 1
    alfa = 1 + c * g
    return (q.sum(0) + alfa - 1) / (q.sum() + (alfa - 1).sum())    # Ec. (5)


def c_desde_slider(u): return float(10 ** u - 1)               # escala logarítmica: u = log10(1 + c)


def n_parametros(M_, K, d):
    """Parámetros libres de la parte propia: K(M−1) pesos y (K−1) + K(d + d(d+1)/2) de la mezcla gaussiana con covarianza completa."""
    return K * (M_ - 1), (K - 1) + K * (d + d * (d + 1) // 2)


def figura_prior(c):
    w0, wc = prior_ejemplo(0), prior_ejemplo(c)
    f = go.Figure()
    for nom, w, col in [(T('c = 0 (sin prior)'), w0, GREY), (T('c elegido = {c}').format(c=f'{c:.1f}'), wc, HOT), (T('Pesos globales g'), PRIOR_G, BASE)]:
        f.add_trace(go.Bar(x=[T('Experto A'), T('Experto B')], y=w, name=nom, marker_color=col, text=[f'{x:.3f}' for x in w], textposition='outside'))
    f.update_yaxes(title=T('Peso π'), range=[0, .8]); f.update_layout(barmode='group')
    return f


def teoria():
    """Tarjetas de la teoría: ecuaciones, prior como clientes ficticios, Proposición 1, por qué OOF y cuántos parámetros."""
    meta = M.metadata(ORIGINAL); conv = a.resultado('convergencia.json'); W = a.resultado('pesos_por_region_r0_f0.csv')
    m_exp, k_final, k_fold, d = len(meta['hiperparametros']['expertos']), conv['params']['K'], len(W), CP.D_PCA
    filas = []
    for nom, k in [(T('Pliegue r0_f0 (mapa de pesos por región)'), k_fold), (T('Modelo final (hold-out)'), k_final)]:
        pw, pr = n_parametros(m_exp, k, d)
        filas.append({T('Caso'): nom, 'M': m_exp, 'K': k, 'd': d, T('Pesos K(M − 1)'): pw, T('Regiones (K − 1) + K(d + d(d+1)/2)'): pr})
    ecs = card(html.H3(T('Las ecuaciones'), className='chart-title'),
               *[html.Div([html.Span(n, className='eq-n'), md(f'$${e}$$'), html.P(T(x), className='muted')], className='eq') for n, e, x in ECUACIONES],
               html.H4(T('Notación (Tabla 3 del paper)')),
               html.Ul([html.Li(md(f'${s}$: ' + T(x))) for s, x in SIMBOLOS], className='simbolos'))
    prior = card(html.H3(T('El prior son clientes ficticios'), className='chart-title'),
                 html.P(T('Con α = 1 + c·g, el paso M suma c·g_m clientes «inventados» al experto m. Ejemplo mínimo: dos expertos, dos clientes y una sola región, un paso EM desde pesos (0,5; 0,5), con pesos globales g = (0,5; 0,5).')),
                 html.P(T('Cliente 1 (se fue): p = 0,8 para A y 0,4 para B. Cliente 2 (se quedó): p = 0,3 para A y 0,6 para B.'), className='muted'),
                 field(T('Fuerza del prior c (escala logarítmica)'), dcc.Slider(0, float(np.log10(201)), .01, value=float(np.log10(11)), id='prior-c', updatemode='drag', allow_direct_input=False,
                                                                               marks={float(np.log10(1 + c)): str(c) for c in [0, 1, 10, 50, 200]}, tooltip={'always_visible': False})),
                 graph(figura_prior(10.0), 300, True, None, id='prior-graf'),
                 html.P(id='prior-texto', className='insight'))
    prop = card(html.H3(T('Proposición 1'), className='chart-title'),
                html.P(T('Con las regiones fijas, el MAP-EM de los pesos cumple:')),
                html.Ol([html.Li(T(x)) for x in [N('F es cóncava sobre el producto de símplex.'), N('Ascenso monótono: F(π) nunca baja entre iteraciones.'),
                                                  N('Óptimo global: F converge al máximo y todo punto límite es un maximizador global.')]]),
                grid(html.Div([html.H4(T('Supuestos y por qué se cumplen')),
                               html.Ul([html.Li([html.B(s + ' '), T(x)]) for s, x in [('S1', N('ℓ_im > 0: las probabilidades se recortan a [10⁻⁶, 1 − 10⁻⁶].')),
                                                                                       ('S2', N('Regiones fijas durante el EM: se estiman antes y no se tocan.')),
                                                                                       ('S3', N('α_km ≥ 1: c ≥ 0 y g está en el símplex.')),
                                                                                       ('S4', N('π⁽⁰⁾ > 0: se arranca en 1/M para todos.'))]])]),
                     html.Div([html.H4(T('Esquema de la prueba')),
                               html.Ol([html.Li(T(x)) for x in [N('Concavidad: log de una función afín positiva es cóncavo, y el log-prior también lo es con α ≥ 1.'),
                                                                 N('Ascenso: por Jensen, el paso E construye una cota inferior que toca a F en π⁽ᵗ⁾, y el paso M la maximiza en forma exacta.'),
                                                                 N('Óptimo global: todo punto límite es estacionario y, por concavidad, un punto estacionario es el máximo global.')]])])),
                html.Div([html.Strong(T('Qué NO garantiza')),
                          html.Ul([html.Li(T(x)) for x in [N('Solo vale para los pesos con las regiones fijas.'), N('La mezcla gaussiana de las regiones no es cóncava: usa semilla fija y tres inicios.'),
                                                            N('Un óptimo global en entrenamiento no implica mejor generalización.')]])], className='note amber'))
    oof = card(html.H3(T('Por qué predicciones fuera de pliegue y expertos congelados'), className='chart-title'),
               html.Ul([html.Li(T(x)) for x in [N('Fuera de pliegue: no se premia al experto que sobreajusta el entrenamiento, como en el stacking.'),
                                                 N('Congelar a los expertos es lo que hace cóncavo el objetivo: solo se estiman los pesos.'),
                                                 N('Se reutilizan modelos ya optimizados y calibrados con Platt, sin reentrenarlos por región.')]]))
    npar = card(html.H3(T('Cuántos parámetros'), className='chart-title'),
                md(r'$K(M-1)$ ' + T('pesos libres') + r' $+\;(K-1)+K\big(d+\tfrac{d(d+1)}{2}\big)$ ' + T('parámetros de las regiones (covarianza completa).')),
                table(pd.DataFrame(filas), page_size=2, wrap=True),
                html.P(T('M sale de la lista de expertos de metadata.json, K del modelo final (convergencia.json) y del mapa de pesos del pliegue r0_f0; d = 2 componentes principales. El paper reporta 60 y 35 con K = 6, el valor del pliegue r0_f0; el modelo final eligió K = {k}.').format(k=k_final), className='insight'))
    return ecs, prior, prop, oof, npar


@callback(Output('prior-graf', 'figure'), Output('prior-texto', 'children'), Input('prior-c', 'value'), State('lang', 'data'))
def actualizar_prior(u, lang='es'):
    set_lang(lang)
    c = c_desde_slider(u or 0); w = prior_ejemplo(c)
    return style(figura_prior(c), 300), T('Con c = {c}, los pesos son ({a}; {b}). Con c = 0 quedan en ({a0}; {b0}); al crecer c se acercan a los globales g.').format(
        c=f'{c:.1f}', a=f'{w[0]:.3f}', b=f'{w[1]:.3f}', a0=f'{prior_ejemplo(0)[0]:.3f}', b0=f'{prior_ejemplo(0)[1]:.3f}')


def original():
    v = a.resultado('veredicto_R3.json'); conv = a.resultado('convergencia.json')
    lp = np.array(conv['log_posterior'])
    fc = go.Figure(go.Scatter(x=np.linspace(0, conv['n_iter'], len(lp)), y=lp, mode='lines', line={'color': BASE, 'width': 2.4}, name='F(π)'))
    fc.update_xaxes(title=T('Iteración del MAP-EM')); fc.update_yaxes(title=T('Log-posterior F(π)'))
    busq = conv['busqueda_log_loss_interno']
    fs = go.Figure()
    for m in [ORIGINAL, MEJOR, 'hist_gb', 'lightgbm']:
        acc = np.minimum.accumulate(busq[m])
        fs.add_trace(go.Scatter(x=list(range(1, len(acc) + 1)), y=acc, mode='lines', name=nombre(m), line={'color': HOT if m == ORIGINAL else (BASE if m == MEJOR else GREY), 'width': 3 if m == ORIGINAL else 2}))
    fs.update_xaxes(title=T('Evaluaciones de TPE')); fs.update_yaxes(title=T('Mejor log-loss interno acumulado'))
    fam = a.resultado('familia_resultados.csv')
    h = fam[(fam.modelo_b == MEJOR) & fam.bloque.isin(['A1_principal_benchmarks', 'A3_principal_friedman', 'C_holdout'])]
    pruebas = pd.DataFrame({T('Prueba'): h.descripcion.fillna(h.prueba), T('Conjunto'): h.dataset, T('Métrica'): h.metrica, T('Diferencia media'): h.dif_media,
                            'p': h.p_crudo, T('p Holm'): h.p_holm, 'Cliff δ': h.cliff, T('Rechaza H0'): h.p_holm < .05})
    rob = a.resultado('robustez_resumen.csv')
    rob = rob[rob.modelo.isin([ORIGINAL, MEJOR])]
    sem = rob[rob.escenario.str.startswith('semilla')]
    fb = go.Figure([go.Box(y=sem[sem.modelo == m].log_loss, name=nombre(m), marker_color=HOT if m == ORIGINAL else BASE, boxpoints='all', jitter=.4, pointpos=0) for m in [ORIGINAL, MEJOR]])
    fb.update_yaxes(title=T('Log-loss externo (10 semillas × 5 pliegues)'))
    esc = rob[~rob.escenario.str.startswith('semilla') & (rob.escenario != 'conforme')].groupby(['escenario', 'modelo']).log_loss.mean().unstack()
    etiquetas = {'ruido_x_05': N('Ruido en X, 5 %'), 'ruido_x_10': N('Ruido en X, 10 %'), 'ruido_x_20': N('Ruido en X, 20 %'), 'ruido_y_05': N('Etiquetas cambiadas, 5 %'),
                 'ruido_y_10': N('Etiquetas cambiadas, 10 %'), 'atipicos_01': N('Atípicos, 1 %'), 'atipicos_05': N('Atípicos, 5 %'), 'n_10': N('10 % de la muestra'), 'n_25': N('25 % de la muestra'), 'n_50': N('50 % de la muestra')}
    resumen = pd.DataFrame({T('Escenario'): [T(etiquetas.get(e, e)) for e in esc.index], 'RegionalMAPEM': esc[ORIGINAL].round(4), T('Logística con splines'): esc[MEJOR].round(4),
                            T('Diferencia'): (esc[ORIGINAL] - esc[MEJOR]).round(4)})
    W = a.resultado('pesos_por_region_r0_f0.csv')
    fw = px.imshow(W.to_numpy(), x=[corto(m) for m in W.columns], y=[T('Región {k}').format(k=k + 1) for k in range(len(W))], text_auto='.2f', aspect='auto',
                   color_continuous_scale=SEQ)
    fw.update_coloraxes(showscale=False)
    condiciones = condiciones_r3(v)
    ecs, prior, prop, oof, npar = teoria()
    return [
        card(html.Div([html.Div([eyebrow(T('VEREDICTO EXPLÍCITO')), html.H2(T('RegionalMAPEM no es superior al mejor benchmark')),
                                 html.P(T('Empata con la logística con splines en Telco (diferencia de {d} en log-loss, δ de Cliff = {c}) y solo es el mejor en media en Iranian. '
                                          'Cumple 1 de las 4 condiciones pre-registradas de superioridad (R3).').format(d=f"{v['diferencia']:+.5f}", c=f"{v['cliff']:+.3f}"))]),
                       html.Ul([html.Li([icon('check' if ok else 'x', 'sm'), ' ', t], className='ok' if ok else 'bad') for t, ok in condiciones], className='checks')], className='verdict'), cls='glow'),
        grid(card(html.H3(T('Descripción'), className='chart-title'),
                  md(T('RegionalMAPEM combina las probabilidades de los 11 benchmarks calibrados con pesos que cambian según la región del cliente: '
                       '$p(y=1\\mid x)=\\sum_k r_k(x)\\sum_m \\pi_{km}\\,p_m(x)$. Las regiones salen de un GMM sobre dos componentes principales de las variables continuas, '
                       'y los pesos se estiman por máxima posterior con EM, con un prior de Dirichlet $\\pi_k\\sim\\mathrm{Dir}(1+c\\,g)$ que los encoge hacia los pesos globales $g$. '
                       'Con regiones fijas la log-posterior es cóncava y el EM converge al óptimo global.')),
                  html.H3(T('Diferencias con la literatura'), className='chart-title'),
                  html.Ul([html.Li(T(x)) for x in [N('Frente a la mezcla de expertos con EM: los expertos no se reentrenan y la compuerta no es supervisada; solo se estiman los pesos.'),
                                                   N('Frente a la selección dinámica: no elige un clasificador por vecindad, mezcla a todos con pesos suaves.'),
                                                   N('Frente al stacking local: no ajusta un metamodelo por región, sino pesos en el símplex con un prior hacia lo global.'),
                                                   N('Frente a un ensamble ponderado: con K = 1 se reduce a él; el prior controla cuánto se aleja cada región.')]])),
             oof),
        ecs, prior, prop,
        grid(card(html.H3(T('Pseudocódigo'), className='chart-title'), dcc.Markdown(PSEUDO, className='prose code'),
                  html.P(T('Implementación propia en numpy y scipy (src/original_model.py), con 12 pruebas unitarias que corren en integración continua.'), className='insight')),
             npar),
        grid(chart(T('Convergencia del MAP-EM · modelo final'), fc, T('La log-posterior nunca baja y se estabiliza tras {n} iteraciones (K = {k}, c = {c}, covarianza {cov}).').format(
                 n=conv['n_iter'], k=conv['params']['K'], c=f"{conv['params']['c']:.2f}", cov=conv['params']['covarianza']), 340, False),
             chart(T('Curva de la búsqueda de hiperparámetros'), fs, T('Mejor log-loss interno acumulado en las 30 evaluaciones de la búsqueda final (5634 clientes).'), 340)),
        card(html.H3(T('Pruebas de hipótesis frente a la logística con splines'), className='chart-title'), table(pruebas, page_size=8, decimals=5, wrap=True),
             html.P(T('Ninguna prueba rechaza H0 tras Holm. El McNemar del hold-out (F1) tiene p crudo bajo, pero no sobrevive a la corrección.'), className='insight')),
        subhead(T('Resumen de los estudios de robustez'), T('Repetición 0, cinco pliegues externos; detalle completo en el capítulo 7 del libro.')),
        grid(chart(T('Estabilidad por semilla'), fb, T('La logística con splines no depende de la semilla; RegionalMAPEM cambia menos de 0,0005 entre semillas, muy por debajo de la variación entre pliegues.'), 360, False),
             card(html.H3(T('Ruido, atípicos y tamaño de muestra'), className='chart-title'), table(resumen, page_size=10),
                  html.P(T('Diferencia negativa: el modelo propio tiene menor log-loss. Ninguna diferencia pasa de 0,003 y el signo cambia entre escenarios.'), className='insight'))),
        chart(T('Pesos por región · repetición 0, pliegue 0'), fw, T('Cada fila es una región. Los pesos cambian entre regiones (HistGradientBoosting va de 0,24 a 0,54), pero el modelo con pesos globales (K = 1) logra el mismo log-loss: en Telco las regiones no aportan.'), 300, False)]


# ---------------------------------------------------------------- protocolo y validación (turno T5)
def condiciones_r3(v):
    return [(T('Mejor log-loss medio que el mejor benchmark'), v['condicion_1']), (T('Al menos 3 pruebas significativas tras Holm'), v['condicion_2']),
            (T('|δ de Cliff| ≥ 0,147'), v['condicion_3']), (T('Consistencia en los 3 conjuntos adicionales'), v['condicion_4'])]


def diseno_validacion():
    """Números del diseño anidado leídos de los resultados y de la ficha del modelo (solo las 8 evaluaciones aleatorias vienen del paper)."""
    import re
    t = a.resultado('metricas_por_pliegue.csv'); t = t[t.conjunto == 'telco']
    meta = M.metadata(ORIGINAL)
    internos = int(re.search(r'(\d+) pliegues internos', meta['busqueda']['objetivo']).group(1))
    hold = meta['metricas_externas']['holdout']['clientes']
    return {'repeticiones': t.rep.nunique(), 'pliegues': t.pliegue.nunique(), 'evaluaciones': t.groupby(['rep', 'pliegue']).ngroups, 'internos': internos,
            'tpe': meta['busqueda']['evaluaciones'], 'aleatorias': CP.TPE_ALEATORIAS, 'holdout': hold, 'desarrollo': meta['entrenamiento']['clientes'],
            'pct_holdout': hold / (hold + meta['entrenamiento']['clientes'])}


def figura_validacion(d):
    cajas = [  # x0, x1, y0, y1, texto, color
        (0, 3, 3.2, 4.2, T('Telco · {n} clientes').format(n=f"{d['desarrollo'] + d['holdout']:,}"), GREY),
        (0, 1.9, 1.6, 2.8, T('Desarrollo · {n} clientes').format(n=f"{d['desarrollo']:,}"), BASE),
        (2.1, 3, 1.6, 2.8, T('Hold-out {p} · {n}<br>sellado, se abre una vez').format(p=f"{d['pct_holdout']:.0%}", n=f"{d['holdout']:,}"), HOT),
        (0, 1.9, 0, 1.2, T('Bucle externo: {r} repeticiones × {k} pliegues<br>= {e} evaluaciones').format(r=d['repeticiones'], k=d['pliegues'], e=d['evaluaciones']), BASE),
        (0, 0.9, -1.8, -0.4, T('Bucle interno: {i} pliegues<br>TPE · {t} evaluaciones<br>({a} aleatorias)').format(i=d['internos'], t=d['tpe'], a=d['aleatorias']), BASE),
        (1.0, 1.9, -1.8, -0.4, T('Predicciones fuera de pliegue<br>de los expertos → pesos π<br>(MAP-EM)'), BASE),
        (2.1, 3, -1.8, 1.2, T('Modelo final con los {n}<br>→ una evaluación<br>en el hold-out').format(n=f"{d['desarrollo']:,}"), HOT)]
    f = go.Figure()
    for x0, x1, y0, y1, txt, col in cajas:
        f.add_shape(type='rect', x0=x0, x1=x1, y0=y0, y1=y1, line={'color': col, 'width': 2}, fillcolor=col, opacity=.18, layer='below')
        f.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=txt, showarrow=False, font={'size': 13})
    for (x, y, ax, ay) in [(.95, 2.8, .95, 3.2), (2.55, 2.8, 2.55, 3.2), (.95, 1.2, .95, 1.6), (.45, -.4, .45, 0), (1.45, -.4, 1.45, 0), (2.55, 1.2, 2.55, 1.6)]:
        f.add_annotation(x=x, y=y, ax=ax, ay=ay, xref='x', yref='y', axref='x', ayref='y', showarrow=True, arrowhead=2, arrowcolor=GREY, text='')
    f.update_xaxes(visible=False, range=[-.05, 3.05]); f.update_yaxes(visible=False, range=[-1.9, 4.3])
    return f


DESVIACIONES = [(N('El log-loss se fijó como métrica principal después de los pilotos.'), N('Se decidió antes de la etiqueta protocolo-v1 y no se cambió después, aunque el resultado no fue significativo.')),
                (N('El hold-out ya se había usado en una entrega anterior (y en pilotos con los 7043 clientes).'), N('Su resultado se reporta solo como evidencia suplementaria; la evidencia principal es la validación anidada.')),
                (N('Friedman (T3) trata los 25 pliegues como bloques aunque comparten clientes.'), N('Se mantuvo por estar pre-registrada, pero se lee como complemento de T1, T2 y T4.')),
                (N('KDDCup09 se evaluó con 2 repeticiones por su costo.'), N('Decisión tomada con los tiempos medidos y antes de ver desempeño; su «no es peor» se declara débil.')),
                (N('La revisión de literatura se apoya en títulos y resúmenes.'), N('Se declara como limitación; dos antecedentes (2010 y 2012) se analizaron solo por su resumen.'))]


def protocolo():
    d = diseno_validacion(); v = a.resultado('veredicto_R3.json'); meta = M.metadata(ORIGINAL)
    congelado = re_fecha(a.documento('MODEL_CARD.md'))
    hitos = [(T('Protocolo congelado'), f'{congelado} · {CP.PROTOCOLO_FECHA[-5:]}', T('Etiqueta de Git protocolo-v1 (commit {c}): hipótesis, métricas, conjuntos, semillas, presupuesto y familia de 223 contrastes.').format(c=CP.PROTOCOLO_COMMIT)),
             (T('Sello SHA-256'), CP.SELLO_FECHA, T('Huella de las {n} tablas del análisis confirmatorio, guardada antes de abrir el hold-out (sello_pre_holdout.json).').format(n=CP.SELLO_TABLAS)),
             (T('Apertura del hold-out'), meta['creado'][:16].replace('T', ' '), T('Modelo final entrenado con los {n} clientes de desarrollo y evaluado una sola vez en los {h} del hold-out.').format(n=d['desarrollo'], h=d['holdout']))]
    tabla = pd.DataFrame({'#': range(1, len(DESVIACIONES) + 1), T('Desviación declarada'): [T(x) for x, _ in DESVIACIONES], T('Cómo se mitiga'): [T(y) for _, y in DESVIACIONES]})
    cumple = sum(ok for _, ok in condiciones_r3(v))
    return [note(T('Qué se valida y cómo'), T('Todo lo que decide el modelo (hiperparámetros, pesos, umbral) se aprende dentro del pliegue de ajuste; el pliegue externo y el hold-out solo se usan para medir.')),
            chart(T('Validación cruzada anidada'), figura_validacion(d),
                  T('{r} × {k} = {e} evaluaciones externas; en cada una, TPE con {t} evaluaciones ({a} aleatorias) sobre {i} pliegues internos. El hold-out de {h} clientes ({p}) se abrió una sola vez.').format(
                      r=d['repeticiones'], k=d['pliegues'], e=d['evaluaciones'], t=d['tpe'], a=d['aleatorias'], i=d['internos'], h=f"{d['holdout']:,}", p=f"{d['pct_holdout']:.0%}"), 470, False),
            grid(card(html.H3(T('Fuga de información: qué evitamos'), className='chart-title'),
                      html.Ul([html.Li(T(x)) for x in [N('Preprocesamiento (escalado y one-hot) dentro de cada pliegue: nunca ve datos de evaluación.'),
                                                        N('Sin SMOTE ni remuestreo antes de partir: no se usa remuestreo en los modelos finales.'),
                                                        N('Calibración de Platt dentro del pliegue de ajuste (cv = 3), no con el pliegue externo.'),
                                                        N('Hold-out sellado: separado antes de todo y evaluado una sola vez, después del sello SHA-256.')]])),
                 card(html.H3(T('Pre-registro: línea de tiempo'), className='chart-title'),
                      html.Ol([html.Li([html.Span(f, className='tl-fecha'), html.Strong(t), html.P(x, className='muted')]) for t, f, x in hitos], className='timeline'),
                      html.P(T('La fecha del protocolo sale de la ficha del modelo y la apertura del hold-out de metadata.json; la hora, el commit y el sello vienen del repositorio del experimento (src/constantes_paper.py).'), className='insight'))),
            card(html.H3(T('Desviaciones declaradas'), className='chart-title'), table(tabla, page_size=5, wrap=True),
                 html.P(T('Fuente: sección «Desviaciones del protocolo» del paper. Ninguna cambia qué se calculó.'), className='insight')),
            card(html.Div([html.Div([eyebrow(T('CRITERIO DE SUPERIORIDAD (R3)')), html.H2(T('Cumple {n} de 4 condiciones').format(n=cumple)),
                                     html.P(T('Las cuatro condiciones se fijaron antes de correr los experimentos y deben cumplirse a la vez. Solo se cumple la primera, y por {d} de log-loss.').format(d=f"{abs(v['diferencia']):.5f}"))]),
                           html.Ul([html.Li([icon('check' if ok else 'x', 'sm'), ' ', t], className='ok' if ok else 'bad') for t, ok in condiciones_r3(v)], className='checks')], className='verdict'))]


def re_fecha(texto):
    import re
    m = re.search(r'protocolo congelado el (\d{4}-\d{2}-\d{2})', texto)
    return m.group(1) if m else CP.PROTOCOLO_FECHA[:10]


# ---------------------------------------------------------------- ficha del modelo
def ficha():
    meta = M.metadata(ORIGINAL)
    filas = pd.DataFrame([(T('Creado'), meta['creado']), (T('Commit del experimento'), meta['fuente']['commit'][:12]), (T('Semilla'), f"{meta['semilla']['valor']} · {meta['semilla']['derivacion']}"),
                          (T('Hiperparámetros'), f"K = {meta['hiperparametros']['K']}, c = {meta['hiperparametros']['c']:.4f}, {meta['hiperparametros']['covarianza']}"),
                          (T('Entrenamiento'), T('{n} clientes, {k} abandonos').format(n=meta['entrenamiento']['clientes'], k=meta['entrenamiento']['abandonos'])),
                          ('scikit-learn · numpy · pandas', f"{meta['versiones']['scikit-learn']} · {meta['versiones']['numpy']} · {meta['versiones']['pandas']}"),
                          (T('Tamaño'), f"{meta['costo']['tamano_mb']} MB + {T('11 expertos')}"), ('SHA-256', meta['verificacion']['sha256'][:16] + '…')], columns=[T('Campo'), T('Valor')])
    return [grid(card(md(a.documento('MODEL_CARD.md')), cls='model-card'),
                 html.Div([card(html.H3(T('Artefacto cargado'), className='chart-title'), table(filas, page_size=10, wrap=True),
                                html.Div([html.A([icon('download'), 'metadata.json'], href=f'/artifacts/{m}/metadata.json', target='_blank', className='chip-link') for m in [ORIGINAL, MEJOR]], className='author-links')),
                           note(T('Usos no recomendados'), T('Decidir de forma automática sobre un cliente sin revisión humana, explicar causas del abandono o aplicarlo a otra población sin volver a validarlo.'), 'amber')]))]
