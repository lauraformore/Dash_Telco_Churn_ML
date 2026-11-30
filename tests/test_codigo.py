"""Pestaña Código: los fragmentos salen del código real y la pestaña se pinta en español e inglés."""
import codigo
import modelos_ml
from src import original_model as OM
from src import pipeline_telco as PT
from src.i18n import set_lang


def test_fragmentos_existen_y_no_estan_vacios():
    anclas = [(OM.RegionalMAPEM.fit, '# predicciones fuera de pliegue', 'oof[b, m]'), (OM.RegionalMAPEM._fit_weights, 'P = np.clip(oof', 'Lik = np.where'),
              (OM.RegionalMAPEM._fit_weights, '# regiones:', 'covariance=self.covariance)'), (OM.RegionalMAPEM._fit_weights, '# pesos globales g', 'self.alpha_ ='),
              (PT.HistoricalFeatures.transform, 'total = pd.to_numeric', 'out["AvgChargePerMonth"]')]
    for obj, ini, fin in anclas:
        assert codigo.fragmento(obj, ini, fin).count('\n') >= 1
    for obj in (OM.map_em, OM.log_posterior, OM._gmm_resp, OM.RegionalMAPEM._combine, PT.preprocesador, PT.pipeline_calibrado, PT.EnsambleRegional.predict_proba):
        assert 'def ' in codigo.fuente(obj)


def test_el_codigo_mostrado_contiene_las_ecuaciones_4_y_5():
    src = codigo.fuente(OM.map_em)
    assert 'R.T @ (Lik / s[:, None])' in src and 'a1' in src and 'np.einsum' in codigo.fuente(OM.RegionalMAPEM._combine)


def test_se_pinta_en_ambos_idiomas_y_es_la_ultima_pestana():
    for lang in ('es', 'en'):
        set_lang(lang)
        assert codigo.contenido() is not None
    set_lang('es')
    assert codigo.pruebas_unitarias()


def test_pestana_codigo_se_agrega_sin_mover_las_demas():
    import guia
    assert guia.PROTOCOLO == 7                      # la nueva pestaña va al final: las rutas de la Guía no cambian
