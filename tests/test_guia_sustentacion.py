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
