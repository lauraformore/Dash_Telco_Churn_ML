"""Guía de sustentación: cada cifra nueva sale de los datos o de src/constantes_paper.py, y todo texto nuevo está traducido."""
import ast
import json

import numpy as np
from plotly.utils import PlotlyJSONEncoder

import analytics as a
import modelos_ml
from i18n import EN, set_lang


def js(x): return json.dumps(x, cls=PlotlyJSONEncoder, ensure_ascii=False)


def textos(nombre):
    for node in ast.walk(ast.parse((a.ROOT / nombre).read_text(encoding='utf-8'))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('T', 'N') and node.args and isinstance(node.args[0], ast.Constant):
            yield node.args[0].value


def test_todo_texto_de_modelos_finales_tiene_traduccion():
    faltan = sorted({t for t in textos('modelos_ml.py') if t not in EN})
    assert not faltan, faltan


# ---------------------------------------------------------------- etapa 1: teoría
def test_pesos_del_ejemplo_del_prior_salen_de_la_ecuacion_5():
    w0, w10, winf = (modelos_ml.prior_ejemplo(c) for c in (0, 10, 1e9))
    assert np.allclose(w0, [.6515, .3485], atol=1e-4) and np.round(w0, 2).tolist() == [.65, .35]
    assert np.allclose(w10, [.5253, .4747], atol=1e-4) and round(float(w10[0]), 3) == .525
    assert np.allclose(winf, modelos_ml.PRIOR_G, atol=1e-6)        # c grande → pesos globales
    for c in (0, 3, 50): assert np.isclose(modelos_ml.prior_ejemplo(c).sum(), 1)
    assert np.isclose(modelos_ml.c_desde_slider(np.log10(11)), 10)


def test_parametros_60_y_35_salen_de_las_formulas():
    from src import constantes_paper as CP
    from src.original_model import RegionalMAPEM
    assert CP.D_PCA == RegionalMAPEM().n_pca == 2
    W = a.resultado('pesos_por_region_r0_f0.csv')
    m = len(modelos_ml.M.metadata('RegionalMAPEM')['hiperparametros']['expertos'])
    assert (m, len(W)) == (11, 6) and modelos_ml.n_parametros(m, len(W), CP.D_PCA) == (60, 35)
    assert modelos_ml.n_parametros(m, a.resultado('convergencia.json')['params']['K'], CP.D_PCA) == (30, 17)   # modelo final, K = 3
    for lang in ('es', 'en'):
        set_lang(lang)
        s = js(modelos_ml.original())
        assert ('Proposition 1' in s) == (lang == 'en') and 'q_{ikm}' in s
        js(modelos_ml.actualizar_prior(1.0, lang))
    set_lang('es')


# ---------------------------------------------------------------- etapa 2: protocolo y validación
def test_protocolo_lee_el_diseno_de_los_datos_y_es_la_octava_pestana():
    d = modelos_ml.diseno_validacion()
    assert (d['repeticiones'], d['pliegues'], d['evaluaciones'], d['internos'], d['tpe'], d['holdout']) == (5, 5, 25, 3, 30, 1409)
    assert round(d['pct_holdout'], 2) == .20 and d['desarrollo'] + d['holdout'] == len(a.RAW)
    assert modelos_ml.re_fecha(a.documento('MODEL_CARD.md')) == '2026-11-08'
    assert len(modelos_ml.DESVIACIONES) == 5
    v = a.resultado('veredicto_R3.json')
    assert sum(ok for _, ok in modelos_ml.condiciones_r3(v)) == 1
    for lang, nombre in (('es', 'Protocolo y validación'), ('en', 'Protocol and validation')):
        s = js(modelos_ml.contenido(lang))
        assert nombre in s and '"value": "7"' in s.replace("'", '"')
    set_lang('es')


# ---------------------------------------------------------------- etapa 3: comparación estadística
def test_familia_de_223_suma_bien_por_bloque_y_holm_rechaza_110():
    t = a.resultado('familia_resultados.csv'); t = t[t.calculada.astype(bool)]
    c = modelos_ml.composicion_familia(t)
    assert c.n.to_dict() == {'A1_principal_benchmarks': 33, 'A2_principal_ablacion': 15, 'A3_principal_friedman': 17, 'B_principal_secundarias': 44,
                             'C_holdout': 3, 'D_adicionales': 99, 'E_entre_conjuntos': 12}
    assert c.n.sum() == 223 and c.rechazan.sum() == 110
    assert not (t[(t.modelo_b == 'logistic_splines') & (t.dataset == 'telco')].p_holm < .05).any()
    p, ph = modelos_ml.p_histgb_telco()
    assert p < .05 < ph                                                       # Wilcoxon crudo bajo, Holm alto
    s = js(modelos_ml.comparacion())
    assert 'Wilcoxon' in s and 'tabla-familia' in s and 'Holm en tres pasos' in s


# ---------------------------------------------------------------- etapa 4: métricas y consistencia
def test_cifras_de_referencia_se_calculan_desde_los_datos():
    p, ll = modelos_ml.prevalencia_y_logloss_base()
    assert round(p, 3) == .265 and round(ll, 3) == .579
    assert round(modelos_ml.cobertura_conforme_validacion('RegionalMAPEM'), 3) == .897    # conforme.csv, repetición 0
    q, cob, _ = modelos_ml.conforme('RegionalMAPEM')
    assert round(cob, 3) == .907                                                        # hold-out, umbral único
    assert round(float(a.telco('resumen_modelos.csv').set_index('modelo').loc['RegionalMAPEM', 'ece_media']), 4) == .0254
    fila = modelos_ml.cliente_demo()
    assert a.RAW.customerID[fila] == '0365-GXEZS' and fila in set(a.TEST_IDS)
    P = a.predicciones_finales(); h = P[P.evaluacion == 'holdout'].set_index('row_id')
    pr, u = h.loc[fila, 'RegionalMAPEM'], modelos_ml.M.metadata('RegionalMAPEM')['umbral_f1']
    assert round(pr * 100, 2) == 34.95 and pr >= u and round(u, 3) == .320 and 1 - pr <= q and pr <= q    # alerta y conjunto con las dos clases
    s = js(modelos_ml.diagnostico_salida('RegionalMAPEM', 'validacion_r0'))
    assert 'predicciones agrupadas' in s and 'media de 25 evaluaciones' in s


# ---------------------------------------------------------------- etapa 5: conclusiones
def test_conclusiones_tienen_limitaciones_trabajo_futuro_y_una_frase():
    import app
    d = a.cohort('train', 'Todos', 'Todos', [0, 72])
    for lang, claves in (('es', ['EN UNA FRASE', 'De dónde sale', 'Poda de expertos', 'La garantía teórica cubre solo los pesos.']),
                         ('en', ['IN ONE SENTENCE', 'Where it comes from', 'Expert pruning', 'The theoretical guarantee covers only the weights.'])):
        set_lang(lang)
        s = json.loads(js(app.PAGES['conclusiones'](d)))
        texto = json.dumps(s, ensure_ascii=False)
        for c in claves: assert c in texto, c
        assert texto.count('KDDCup09') == 1                    # la limitación no se duplica
    set_lang('es')


# ---------------------------------------------------------------- etapa 6: guía
def test_guia_rutas_abren_la_pestana_indicada_y_respuestas_salen_de_los_datos():
    import app
    import guia
    assert [t[0] for t in guia.TURNOS] == ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'P']
    assert guia.TURNOS[-2][4] == guia.EXPOSICION == 900 and all(a < b for *_, a, b, _ in guia.TURNOS)
    d = a.cohort('train', 'Todos', 'Todos', [0, 72])
    etiquetas = {'modelos_ml': ['Tabla de líderes', 'Predicción en vivo', 'Diagnóstico', 'Interpretabilidad global', 'Comparación estadística',
                                'Modelo original', 'Ficha del modelo', 'Protocolo y validación']}
    set_lang('es')
    for *_, ruta in guia.TURNOS:
        for _, destino in ruta:
            clave, _, n = destino.lstrip('#').partition('/')
            assert clave in app.PAGES
            if n:
                pag = app.abrir_pestana(app.PAGES[clave](d), n)
                s = json.loads(js(pag))
                tabs = []
                def busca(x):
                    if isinstance(x, dict):
                        if x.get('type') == 'Tabs': tabs.append(x['props'])
                        for v in x.values(): busca(v)
                    elif isinstance(x, list):
                        for v in x: busca(v)
                busca(s)
                assert tabs[0]['value'] == n
                if clave in etiquetas: assert tabs[0]['children'][int(n)]['props']['label'] == etiquetas[clave][int(n)]
    r = guia.respuestas()
    assert len(r) == 10 and all(q and t for q, t in r)
    x = guia.datos_respuestas()
    assert x['n'] == 223 and round(x['equiv'], 4) == .9968 and x['p_hgb'] < .05 < x['ph_hgb']
    assert x['ll_k1'] < x['ll_orig'] < x['ll_sin_prior']           # las regiones no aportan; el prior sí
    for lang in ('es', 'en'):
        set_lang(lang)
        s = js(app.PAGES['guia'](d))
        assert ('Defense guide' in s) == (lang == 'en') and '#modelos_ml/7' in s
    set_lang('es')
    faltan = sorted({t for t in textos('guia.py') if t not in EN})
    assert not faltan, faltan


# ---------------------------------------------------------------- bot de la sustentación
def test_calentar_deja_listo_el_cliente_demo_y_el_bot_lo_reporta(monkeypatch, capsys):
    import importlib.util
    import time
    import app
    r = app.server.test_client().get('/calentar')
    assert r.status_code == 200 and r.get_json()['status'] == 'ok' and r.get_json()['iniciado']
    for _ in range(120):
        if modelos_ml.estado_precalentado()['listo']: break
        time.sleep(1)
    assert modelos_ml.estado_precalentado()['listo']
    assert modelos_ml.explicar.cache_info().currsize >= 1          # la predicción del cliente demo ya está en caché
    spec = importlib.util.spec_from_file_location('bot', a.ROOT / 'scripts' / 'bot_sustentacion.py')
    bot = importlib.util.module_from_spec(spec); spec.loader.exec_module(bot)
    monkeypatch.setattr(bot, 'visitar', lambda url, espera=90: (0.2, app.server.test_client().get('/calentar').get_json()))
    assert bot.main(['--una-vez']) == 0 and 'listo para presentar' in capsys.readouterr().out
