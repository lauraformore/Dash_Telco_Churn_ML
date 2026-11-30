"""Pestaña «Código» de Modelos finales: las partes del código donde viven las ecuaciones y el pipeline, en orden.

Los fragmentos no se copian a mano: se leen del código fuente real (src/original_model.py y src/pipeline_telco.py)
con `inspect`, así que lo que se ve en pantalla es siempre lo que corre. Si alguien cambia esas funciones y mueve
una línea ancla, tests/test_codigo.py avisa.
"""
import inspect
import re
import textwrap

import pandas as pd
from dash import dcc, html

from analytics import ROOT, resultado
from src import original_model as OM
from src import pipeline_telco as PT
from src.i18n import EN, T
from src.ui import card, grid, md, table, tabs


def t(es, en):
    """Texto en español con su traducción registrada; devuelve el del idioma activo."""
    EN.setdefault(es, en)
    return T(es)


# ---------------------------------------------------------------- lectura del código real
def fuente(objeto):
    return textwrap.dedent(inspect.getsource(objeto)).rstrip()


def fragmento(objeto, inicio, fin=None):
    """Líneas del código de `objeto` desde la primera que contiene `inicio` hasta la primera posterior que contiene `fin`."""
    lineas = inspect.getsource(objeto).splitlines()
    i = next(k for k, l in enumerate(lineas) if inicio in l)
    j = i if fin is None else next(k for k in range(i, len(lineas)) if fin in lineas[k])
    return textwrap.dedent('\n'.join(lineas[i:j + 1])).rstrip()


def bloque(codigo, archivo, donde):
    """Bloque de código con la ruta del archivo encima."""
    return html.Div([html.Div([html.Span(archivo, className='code-arch'), html.Span(' · ' + donde, className='muted')], className='code-ruta'),
                     dcc.Markdown(f'```python\n{codigo}\n```', className='prose code')], className='code-bloque')


def ecuacion(num, latex, texto):
    return html.Div([html.Span(num, className='eq-n'), md(f'$${latex}$$'), html.P(texto, className='muted')], className='eq')


def paso(titulo, ecs, bloques, decir, nota=None):
    """Una pantalla: ecuación(es) arriba, código debajo y una frase para decir en voz alta."""
    return [card(html.H3(titulo, className='chart-title'), *ecs, *bloques, html.P(decir, className='insight'), *([nota] if nota is not None else []))]


ORIG, PIPE = 'src/original_model.py', 'src/pipeline_telco.py'


# ---------------------------------------------------------------- contenido
def pruebas_unitarias():
    texto = (ROOT / 'tests' / 'test_original_model.py').read_text(encoding='utf-8')
    return re.findall(r'^def (test_\w+)', texto, flags=re.M)


def mapa():
    conv = resultado('convergencia.json'); p = conv['params']
    filas = [(t('1 · Preprocesamiento', '1 · Preprocessing'), t('Limpia, escala y codifica las 19 variables; todo se ajusta solo con entrenamiento.', 'Cleans, scales and encodes the 19 variables; everything is fitted on training data only.'), '—', 'pipeline_telco.py · preprocesador'),
             (t('2 · Expertos y fuera de pliegue', '2 · Experts and out-of-fold'), t('Once benchmarks calibrados con Platt; sus probabilidades fuera de pliegue alimentan al modelo.', 'Eleven Platt-calibrated benchmarks; their out-of-fold probabilities feed the model.'), 'p_m(x)', 'pipeline_telco.py · pipeline_calibrado · original_model.py · RegionalMAPEM.fit'),
             (t('3 · Verosimilitud', '3 · Likelihood'), t('Qué probabilidad dio cada experto a lo que de verdad pasó con cada cliente.', 'The probability each expert gave to what actually happened to each client.'), 'ℓ_im', 'original_model.py · _fit_weights'),
             (t('4 · Regiones', '4 · Regions'), t('Cuantiles normales → 2 componentes principales → mezcla gaussiana; pertenencia suave r_k(x).', 'Normal scores → 2 principal components → Gaussian mixture; soft membership r_k(x).'), 'r_k(x)', 'original_model.py · _fit_weights · _gmm_resp'),
             (t('5 · Prior', '5 · Prior'), t('Pesos globales g y prior de Dirichlet α = 1 + c·g.', 'Global weights g and Dirichlet prior α = 1 + c·g.'), 'Ec. (3)', 'original_model.py · _fit_weights'),
             (t('6 · Objetivo', '6 · Objective'), t('La log-posterior F(π) que se maximiza.', 'The log-posterior F(π) being maximized.'), 'Ec. (3)', 'original_model.py · log_posterior'),
             (t('7 · MAP-EM', '7 · MAP-EM'), t('Paso E (responsabilidades) y paso M (forma cerrada) hasta converger.', 'E-step (responsibilities) and M-step (closed form) until convergence.'), 'Ec. (4) y (5)', 'original_model.py · map_em'),
             (t('8 · Predicción', '8 · Prediction'), t('Mezcla de los 11 expertos con los pesos de cada región.', 'Mix of the 11 experts with each region\'s weights.'), 'Ec. (2)', 'original_model.py · _combine · pipeline_telco.py · EnsambleRegional')]
    pipeline = pd.DataFrame(filas, columns=[t('Paso', 'Step'), t('Qué hace', 'What it does'), t('Ecuación', 'Equation'), t('Dónde está', 'Where it lives')])
    dic = [('p_m(x)', 'P, oof, expert_proba', '_fit_weights · _combine'), ('ℓ_im', 'Lik', '_fit_weights · map_em'), ('r_ik  (r_k(x))', 'R, _regions(X)', '_regions · _gmm_resp'),
           ('π_km', 'pi, weights_', 'map_em · _combine'), ('g_m', 'global_weights_', '_fit_weights'), ('c', 'prior_strength', '__init__'), ('α_km = 1 + c·g_m', 'alpha, alpha_', '_fit_weights'),
           ('q_ikm', t('implícito: pi * (R.T @ (Lik / s[:, None]))', 'implicit: pi * (R.T @ (Lik / s[:, None]))'), 'map_em'), ('F(π)', 'log_posterior, history_', 'log_posterior · map_em'),
           ('K, M, d', 'n_regions, Lik.shape[1], n_pca', '__init__')]
    dicc = pd.DataFrame(dic, columns=[t('Símbolo', 'Symbol'), t('En el código', 'In the code'), t('Función', 'Function')])
    llamada = (f'comb = RegionalMAPEM(n_regions={p["K"]}, prior_strength={p["c"]:.4f}, covariance="{p["covarianza"]}", n_pca=2)\n'
               'comb.fit_from_predictions(Z, y, O, expert_names=BENCHMARKS)   # Z: preprocesado · O: fuera de pliegue (n × 11)\n'
               'ens = EnsambleRegional(preprocesador().fit(X), comb, BENCHMARKS).conectar(modelos)\n'
               'p = ens.predict_proba(X_nuevo)[:, 1]                           # Ec. (2) desde las 19 variables')
    return [card(html.H3(t('El pipeline, del dato a la probabilidad', 'The pipeline, from data to probability'), className='chart-title'), table(pipeline, page_size=8, wrap=True),
                 html.P(t('Cada pestaña de abajo es un paso: ecuación arriba, código real debajo. El código se lee directamente de src/, es el mismo que corre en el tablero.',
                          'Each tab below is one step: equation on top, real code underneath. The code is read straight from src/; it is the same code that runs in the dashboard.'), className='insight')),
            grid(card(html.H3(t('Diccionario: ecuación → código', 'Dictionary: equation → code'), className='chart-title'), table(dicc, page_size=10, wrap=True)),
                 card(html.H3(t('El modelo final en cuatro líneas', 'The final model in four lines'), className='chart-title'), bloque(llamada, 'scripts/construir_artefactos.py', t('llamada simplificada', 'simplified call')),
                      html.P(t('K, c y la covarianza son los de la búsqueda final (convergencia.json).', 'K, c and the covariance are the ones from the final search (convergencia.json).'), className='muted')))]


def contenido():
    ecs = {'p': ecuacion('(2)', r'\hat p(y=1\mid x)=\sum_{k=1}^{K} r_k(x)\sum_{m=1}^{M}\pi_{km}\,p_m(x)', t('Predicción: mezcla de los expertos con los pesos de cada región.', 'Prediction: mix of the experts with each region\'s weights.')),
           'F': ecuacion('(3)', r'F(\pi)=\sum_{i}\log\Big(\sum_{k}\sum_{m} r_{ik}\,\pi_{km}\,\ell_{im}\Big)+\sum_{k,m}(\alpha_{km}-1)\log\pi_{km},\quad \alpha_{km}=1+c\,g_m', t('Log-verosimilitud más log-prior de Dirichlet.', 'Log-likelihood plus Dirichlet log-prior.')),
           'q': ecuacion('(4)', r"q_{ikm}=\frac{r_{ik}\,\pi_{km}\,\ell_{im}}{\sum_{k',m'} r_{ik'}\,\pi_{k'm'}\,\ell_{im'}}", t('Paso E: cuánto explica cada par (región, experto) al cliente i.', 'E-step: how much each (region, expert) pair explains client i.')),
           'pi': ecuacion('(5)', r"\pi_{km}=\frac{\sum_i q_{ikm}+\alpha_{km}-1}{\sum_i\sum_{m'} q_{ikm'}+\sum_{m'}(\alpha_{km'}-1)}", t('Paso M: forma cerrada; el prior suma α − 1 clientes ficticios.', 'M-step: closed form; the prior adds α − 1 pseudo-clients.'))}
    ver = [html.Strong(t('Verificación', 'Verification') + f': {len(pruebas_unitarias())} ' + t('pruebas unitarias de este módulo (tests/test_original_model.py)', 'unit tests for this module (tests/test_original_model.py)')),
           html.Ul([html.Li(n) for n in pruebas_unitarias()])]
    pasos = [
        (t('Mapa', 'Map'), mapa()),
        (t('1 · Preprocesamiento', '1 · Preprocessing'),
         paso(t('Paso 1 · Del dato crudo a la matriz numérica', 'Step 1 · From raw data to the numeric matrix'), [],
              [bloque(fuente(PT.preprocesador), PIPE, 'preprocesador()'), bloque(fragmento(PT.HistoricalFeatures.transform, 'total = pd.to_numeric', 'out["AvgChargePerMonth"]'), PIPE, 'HistoricalFeatures.transform')],
              t('Una sola frase: el escalado y la codificación se ajustan dentro del entrenamiento; el hold-out solo se transforma.', 'One sentence: scaling and encoding are fitted inside training; the hold-out is only transformed.'))),
        (t('2 · Expertos y fuera de pliegue', '2 · Experts and out-of-fold'),
         paso(t('Paso 2 · Once expertos calibrados y sus predicciones fuera de pliegue', 'Step 2 · Eleven calibrated experts and their out-of-fold predictions'),
              [ecuacion('', r'p_m(x)\in[0,1],\quad m=1,\dots,11', t('Probabilidad calibrada de abandono del experto m; en el ajuste, siempre de un modelo que no vio al cliente.', 'Calibrated churn probability of expert m; at fit time, always from a model that did not see the client.'))],
              [bloque(fuente(PT.pipeline_calibrado), PIPE, 'pipeline_calibrado()'), bloque(fragmento(OM.RegionalMAPEM.fit, '# predicciones fuera de pliegue', 'oof[b, m]'), ORIG, 'RegionalMAPEM.fit')],
              t('Fuera de pliegue evita premiar al experto que memoriza; Platt deja a todos en la misma escala de probabilidad.', 'Out-of-fold avoids rewarding the expert that memorizes; Platt puts everyone on the same probability scale.'))),
        (t('3 · Verosimilitud', '3 · Likelihood'),
         paso(t('Paso 3 · Qué tan bien le fue a cada experto con cada cliente', 'Step 3 · How well each expert did on each client'),
              [ecuacion('', r'\ell_{im}=p_m(x_i)^{y_i}\,\big(1-p_m(x_i)\big)^{1-y_i}', t('Verosimilitud del experto m en el cliente i.', 'Likelihood of expert m on client i.'))],
              [bloque(fragmento(OM.RegionalMAPEM._fit_weights, 'P = np.clip(oof', 'Lik = np.where'), ORIG, 'RegionalMAPEM._fit_weights')],
              t('Si el cliente se fue (y = 1) cuenta p; si se quedó, 1 − p. El recorte a [10⁻⁶, 1 − 10⁻⁶] es el supuesto S1 de la Proposición 1.', 'If the client left (y = 1) it counts p; if they stayed, 1 − p. Clipping to [10⁻⁶, 1 − 10⁻⁶] is assumption S1 of Proposition 1.'))),
        (t('4 · Regiones', '4 · Regions'),
         paso(t('Paso 4 · Regiones suaves con una mezcla gaussiana', 'Step 4 · Soft regions with a Gaussian mixture'),
              [ecuacion('', r'r_{k}(x)=\frac{w_k\,\mathcal N(z\mid\mu_k,\Sigma_k)}{\sum_{j} w_j\,\mathcal N(z\mid\mu_j,\Sigma_j)},\quad z=\mathrm{PCA}_2\!\big(\Phi^{-1}(\text{rangos})\big)', t('Pertenencia suave del cliente a la región k; suma 1 sobre k.', 'Soft membership of the client in region k; sums to 1 over k.'))],
              [bloque(fragmento(OM.RegionalMAPEM._fit_weights, '# regiones:', 'covariance=self.covariance)'), ORIG, 'RegionalMAPEM._fit_weights'), bloque(fuente(OM._gmm_resp), ORIG, '_gmm_resp')],
              t('Las regiones se estiman antes y no se tocan durante el EM (supuesto S2); el GMM no es cóncavo, por eso semilla fija y tres inicios.', 'Regions are estimated beforehand and left alone during the EM (assumption S2); the GMM is not concave, hence a fixed seed and three starts.'))),
        (t('5 · Prior', '5 · Prior'),
         paso(t('Paso 5 · Pesos globales y prior hacia lo global', 'Step 5 · Global weights and prior toward the global'),
              [ecuacion('(3)', r'\alpha_{km}=1+c\,g_m,\qquad g=\arg\max_{\pi}\ \text{(EM con }K=1\text{, sin prior)}', t('El prior suma c·g_m clientes ficticios al experto m en cada región.', 'The prior adds c·g_m pseudo-clients to expert m in every region.'))],
              [bloque(fragmento(OM.RegionalMAPEM._fit_weights, '# pesos globales g', 'self.alpha_ ='), ORIG, 'RegionalMAPEM._fit_weights')],
              t('Con c = 0 cada región queda libre; al crecer c, todas se acercan a los pesos globales. Es la misma línea de la pestaña Modelo original.', 'With c = 0 every region is free; as c grows, all approach the global weights. It is the same line as in the Original model tab.'))),
        (t('6 · Objetivo F(π)', '6 · Objective F(π)'),
         paso(t('Paso 6 · La función que se maximiza', 'Step 6 · The function being maximized'), [ecs['F']],
              [bloque(fuente(OM.log_posterior), ORIG, 'log_posterior()')],
              t('Dos líneas, dos términos de la Ec. (3): el logaritmo de la mezcla y el log-prior. Con regiones fijas es cóncava.', 'Two lines, two terms of Eq. (3): the log of the mixture and the log-prior. With fixed regions it is concave.'))),
        (t('7 · MAP-EM', '7 · MAP-EM'),
         paso(t('Paso 7 · Las dos ecuaciones del algoritmo', 'Step 7 · The algorithm\'s two equations'), [ecs['q'], ecs['pi']],
              [bloque(fuente(OM.map_em), ORIG, 'map_em()')],
              t('El paso E y el paso M caben en una línea de matrices: pi * (R.T @ (Lik / s)) + a1, normalizado por fila. F nunca baja y se detiene cuando su cambio relativo es ≤ tol.', 'The E and M steps fit in one matrix line: pi * (R.T @ (Lik / s)) + a1, normalized per row. F never decreases and it stops when its relative change is ≤ tol.'))),
        (t('8 · Predicción', '8 · Prediction'),
         paso(t('Paso 8 · De las 19 variables de un cliente a su probabilidad', 'Step 8 · From a client\'s 19 variables to their probability'), [ecs['p']],
              [bloque(fuente(OM.RegionalMAPEM._combine), ORIG, 'RegionalMAPEM._combine'), bloque(fuente(PT.EnsambleRegional.predict_proba), PIPE, 'EnsambleRegional.predict_proba')],
              t('Es la Ec. (2) en una línea de einsum: regiones del cliente × pesos de cada región × probabilidades de los 11 expertos.', 'It is Eq. (2) in one einsum line: the client\'s regions × each region\'s weights × the 11 experts\' probabilities.'),
              nota=html.Div(ver, className='note'))),
    ]
    return html.Div([html.P(t('Código real de src/, ordenado de los datos a la predicción. Cada paso muestra su ecuación y el fragmento donde vive.', 'Real code from src/, ordered from data to prediction. Each step shows its equation and the snippet where it lives.'), className='muted'),
                     tabs('codigo-tabs', pasos)])
