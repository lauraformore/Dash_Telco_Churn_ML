"""Página «Guía» de la sustentación: tabla de turnos con la ruta de clics, cronómetro flotante y preguntas probables.

Las rutas son enlaces `#pagina/pestaña` (el número es la posición de la pestaña, desde 0); app.route abre esa pestaña.
Las cifras de las respuestas se leen de data/resultados/ y de los metadata.json de artifacts/.
"""
import json

from dash import ClientsideFunction, Input, Output, State, clientside_callback, dcc, html  # noqa: F401

from analytics import resultado, telco
from src import modelos as M
from src.i18n import EN, N, T
from src.icons import icon
from src.ui import card, eyebrow, note, page_head, subhead

# pestañas (posición desde 0)
EDA_RESUMEN, PREP_PASOS = 5, 0
LIDERES, PREDICCION, DIAGNOSTICO, COMPARACION, ORIGINAL, FICHA, PROTOCOLO = 0, 1, 2, 4, 5, 6, 7

#   turno, habla, tema, inicio y fin (segundos), ruta [(texto, destino)]
TURNOS = [
    ('T1', 'Natalý', N('Problema, datos y preparación'), 0, 120,
     [(N('Introducción'), '#introduccion'), (N('Análisis exploratorio · 6 · Resumen'), f'#eda/{EDA_RESUMEN}'), (N('Preprocesamiento · 1 · Pasos'), f'#preprocesamiento/{PREP_PASOS}')]),
    ('T2', 'Natalý', N('El modelo propio frente a la literatura'), 120, 240,
     [(N('Modelo original: Descripción y Diferencias con la literatura'), f'#modelos_ml/{ORIGINAL}')]),
    ('T3', 'Laura', N('Teoría: ecuaciones, prior y Proposición 1'), 240, 360,
     [(N('Modelo original: Ecuaciones, Prior, Proposición 1, Pseudocódigo, Convergencia'), f'#modelos_ml/{ORIGINAL}')]),
    ('T4', 'Natalý', N('Cómo se eligieron los modelos y el protocolo'), 360, 450,
     [(N('Tabla de líderes · Cómo se eligieron'), f'#modelos_ml/{LIDERES}'), (N('Protocolo y validación'), f'#modelos_ml/{PROTOCOLO}')]),
    ('T5', 'Laura', N('Validación anidada y pre-registro'), 450, 540,
     [(N('Protocolo y validación'), f'#modelos_ml/{PROTOCOLO}'), (N('Ficha del modelo'), f'#modelos_ml/{FICHA}')]),
    ('T6', 'Laura', N('Resultados y pruebas estadísticas'), 540, 660,
     [(N('Tabla de líderes'), f'#modelos_ml/{LIDERES}'), (N('Comparación estadística'), f'#modelos_ml/{COMPARACION}'), (N('Modelo original · Veredicto'), f'#modelos_ml/{ORIGINAL}')]),
    ('T7', 'Natalý', N('Pesos por región, predicción y diagnóstico'), 660, 780,
     [(N('Modelo original · Pesos por región'), f'#modelos_ml/{ORIGINAL}'), (N('Predicción en vivo'), f'#modelos_ml/{PREDICCION}'), (N('Diagnóstico'), f'#modelos_ml/{DIAGNOSTICO}')]),
    ('T8', 'Laura', N('Ficha, limitaciones y conclusiones'), 780, 900,
     [(N('Ficha del modelo'), f'#modelos_ml/{FICHA}'), (N('Conclusiones'), '#conclusiones')]),
    ('P', N('Ambas'), N('Preguntas'), 900, 1200, []),
]
EXPOSICION = 900   # 15 minutos de exposición; las preguntas van después


def mmss(s): return f'{s // 60}:{s % 60:02d}'


def datos_respuestas():
    """Cifras de las respuestas, calculadas desde los resultados y los metadata.json."""
    fam = resultado('familia_resultados.csv'); fam = fam[fam.calculada.astype(bool)]
    h = fam[(fam.modelo_b == 'hist_gb') & (fam.dataset == 'telco') & (fam.metrica == 'log_loss') & (fam.prueba == 'T4')].iloc[0]
    rope = resultado('bayesiana_rope.csv').set_index(['conjunto', 'rival']).loc[('telco', 'logistic_splines')]
    r = telco('resumen_modelos.csv').set_index('modelo').log_loss_media
    c = resultado('conforme.csv'); c = c[(c.modelo == 'RegionalMAPEM') & (c.nominal == .9)]
    v = resultado('veredicto_R3.json')
    meta, spl = M.metadata('RegionalMAPEM'), M.metadata('logistic_splines')
    total_mb = sum(M.metadata(m)['costo']['tamano_mb'] for m in M.MODELOS)
    return {'n': len(fam), 'umbral': .05 / len(fam), 'p_hgb': h.p_crudo, 'ph_hgb': h.p_holm, 'equiv': rope.p_equivalentes, 'dif': v['diferencia'], 'cliff': v['cliff'],
            'll_k1': r['mapem_K1'], 'll_orig': r['RegionalMAPEM'], 'll_sin_prior': r['mapem_sin_prior'], 'cob': c.cobertura.mean(), 'dos_clases': 1 - c.singleton.mean(),
            'ms': meta['costo']['ms_por_cliente_lote_200'], 'ms_spl': spl['costo']['ms_por_cliente_lote_200'], 'mb': total_mb, 'mb_spl': spl['costo']['tamano_mb']}


PREGUNTAS = [
    (N('¿Qué garantiza exactamente la Proposición 1?'),
     N('Con las regiones fijas, F es cóncava y el MAP-EM sube en cada iteración hasta el óptimo global de los pesos. No cubre la mezcla gaussiana de las regiones ni promete generalizar mejor.')),
    (N('¿Por qué Holm y no Bonferroni, o ninguna corrección?'),
     N('Son {n} contrastes en una sola familia fijada antes de correr: sin corregir, alguno saldría significativo por azar. Holm controla el error de familia igual que Bonferroni, pero es más potente; el umbral más exigente es {u}.')),
    (N('¿Por qué log-loss y no F1?'),
     N('El log-loss evalúa la probabilidad completa y es una regla de puntuación propia; el F1 depende del umbral. La elección se hizo después de los pilotos, pero antes de congelar el protocolo, y está declarada como desviación.')),
    (N('¿Empatar significa que no hay diferencia?'),
     N('No: no rechazar no prueba igualdad. Lo que sí dicen los datos es que la diferencia ({d}) y el δ de Cliff ({c}) son despreciables, y la prueba bayesiana da {e} de probabilidad de equivalencia práctica (ROPE ±0,001).')),
    (N('¿Y frente a HistGradientBoosting?'),
     N('En Telco el Wilcoxon crudo da p = {p}, pero tras Holm sube a {ph}. Es evidencia débil, no una diferencia demostrada.')),
    (N('¿No es un problema que el hold-out ya se hubiera usado?'),
     N('Sí, y está declarado. Por eso el hold-out es evidencia suplementaria; la evidencia principal es la validación anidada 5 × 5, y sus tablas se sellaron con SHA-256 antes de abrirlo.')),
    (N('¿Cuánto cuesta usar RegionalMAPEM?'),
     N('Necesita a los 11 expertos: {ms} ms por cliente frente a {ms_spl} ms de la logística con splines, y unos {mb} MB entre todos los modelos frente a {mb_spl} MB. Con el mismo log-loss, la logística con splines es más barata.')),
    (N('¿Las regiones no son arbitrarias? ¿Aportan algo?'),
     N('Se fijaron con una regla general, sin mirar desempeño. En Telco no aportan: los pesos globales (K = 1) logran {k1} frente a {orig} del modelo completo. El prior sí ayuda: sin él, el log-loss sube a {sp}.')),
    (N('¿Qué significa el conjunto conforme?'),
     N('Con cobertura nominal del 90 %, el conjunto contiene la clase real en el {cob} de los clientes de la validación. Si trae las dos clases ({dos} de los clientes), el modelo no tiene certeza suficiente.')),
    (N('¿Por qué no usaron SMOTE en los modelos finales?'),
     N('SMOTE ayuda al F1, pero distorsiona las probabilidades. Como la métrica es el log-loss, el desbalance se trata como parte del problema probabilístico y Platt corrige la escala, dentro del pliegue.')),
]


def respuestas():
    x = datos_respuestas()
    f = {'n': x['n'], 'u': f"{x['umbral']:.1e}", 'd': f"{x['dif']:+.5f}", 'c': f"{x['cliff']:+.3f}", 'e': f"{x['equiv']:.1%}", 'p': f"{x['p_hgb']:.3f}", 'ph': f"{x['ph_hgb']:.3f}",
         'ms': f"{x['ms']:.2f}", 'ms_spl': f"{x['ms_spl']:.2f}", 'mb': f"{x['mb']:.0f}", 'mb_spl': f"{x['mb_spl']:.2f}", 'k1': f"{x['ll_k1']:.5f}", 'orig': f"{x['ll_orig']:.5f}",
         'sp': f"{x['ll_sin_prior']:.5f}", 'cob': f"{x['cob']:.1%}", 'dos': f"{x['dos_clases']:.0%}"}
    return [(T(q), T(r).format(**f)) for q, r in PREGUNTAS]


def pagina(_d=None):
    filas = [html.Tr([html.Td(html.B(t)), html.Td(T(h)), html.Td(T(tema)), html.Td(f'{mmss(a)}–{mmss(b)}', className='nowrap'),
                      html.Td(html.Div([html.A(T(txt), href=dst, className='chip-link ruta') for txt, dst in ruta] or [html.Span('—', className='muted')], className='rutas'))])
             for t, h, tema, a, b, ruta in TURNOS]
    return html.Div([
        page_head(T('Guía de sustentación'), T('Quién habla, de qué, cuántos minutos y por dónde hacer clic. Cada ruta lleva a la pestaña exacta.')),
        card(html.Div([html.Div([eyebrow(T('CRONÓMETRO')), html.P(T('Cuenta regresiva de 15:00 con marcas en cada cambio de turno. Queda flotando en la esquina inferior izquierda mientras navegas.'), className='muted')]),
                       html.Button([icon('hourglass', 'sm'), T('Mostrar u ocultar el cronómetro')], id='crono-mostrar', className='btn primary', n_clicks=0)], className='guia-crono')),
        subhead(T('Turnos'), T('15 minutos de exposición y 5 de preguntas.')),
        card(html.Table([html.Thead(html.Tr([html.Th(T(c)) for c in [N('Turno'), N('Habla'), N('Tema'), N('Minutos'), N('Ruta de clics')]])), html.Tbody(filas)], className='guia-tabla')),
        subhead(T('Preguntas probables'), T('Respuestas de una a tres líneas; las cifras salen de los resultados.')),
        html.Div([html.Details([html.Summary(q), html.P(r)], className='details pregunta') for q, r in respuestas()], className='preguntas'),
        note(T('Antes de empezar'), T('Abre el Dash unos minutos antes: la predicción del cliente de demostración (0365-GXEZS) se calcula sola en segundo plano y luego aparece al instante.'))])


# ---------------------------------------------------------------- cronómetro flotante (vive en el layout de app.py)
def cronometro():
    marcas = [html.I(style={'left': f'{100 * a / EXPOSICION:.2f}%'}, title=t) for t, _, _, a, _, _ in TURNOS if 0 < a < EXPOSICION]
    return html.Div([
        dcc.Store(id='crono-estado', storage_type='session', data={'t0': None, 'acum': 0}), dcc.Store(id='crono-visible', storage_type='session', data=False),
        dcc.Interval(id='crono-tick', interval=500, disabled=True),
        html.Div([html.Strong('15:00', id='crono-tiempo'), html.Span('T1 · Natalý', id='crono-turno')], className='crono-head'),
        html.Div([html.Div(id='crono-barra', className='crono-fill'), *marcas], className='crono-bar'),
        html.Div([html.Button('▶', id='crono-play', className='btn small', n_clicks=0), html.Button('↺', id='crono-reset', className='btn ghost small', n_clicks=0),
                  html.Button('×', id='crono-cerrar', className='btn ghost small', n_clicks=0)], className='crono-btns')], id='crono', className='crono oculto')


_TURNOS_JS = json.dumps([[t, h, a, b] for t, h, _, a, b, _ in TURNOS], ensure_ascii=False)
_TEXTOS_JS = json.dumps({'es': {k: k for k in (N('Preguntas'), N('Ambas'))}, 'en': {k: EN.get(k, k) for k in ('Preguntas', 'Ambas')}}, ensure_ascii=False)

clientside_callback(
    """function(play, reset, st){
        const now = Date.now(), t = (window.dash_clientside.callback_context.triggered[0] || {}).prop_id || '';
        st = st || {t0: null, acum: 0};
        if (t.startsWith('crono-reset')) return [{t0: null, acum: 0}, true];
        if (t.startsWith('crono-play')) {
            if (st.t0) return [{t0: null, acum: st.acum + (now - st.t0) / 1000}, true];
            return [{t0: now, acum: st.acum}, false];
        }
        return [st, !st.t0];
    }""",
    Output('crono-estado', 'data'), Output('crono-tick', 'disabled'), Input('crono-play', 'n_clicks'), Input('crono-reset', 'n_clicks'), State('crono-estado', 'data'))

clientside_callback(
    """function(_n, st, lang){
        const turnos = """ + _TURNOS_JS + """, textos = """ + _TEXTOS_JS + """, total = """ + str(EXPOSICION) + """;
        st = st || {t0: null, acum: 0};
        const s = Math.floor(st.acum + (st.t0 ? (Date.now() - st.t0) / 1000 : 0));
        const r = total - s, a = Math.abs(r), txt = (r < 0 ? '+' : '') + Math.floor(a / 60) + ':' + String(a % 60).padStart(2, '0');
        const tu = turnos.find(x => s >= x[2] && s < x[3]) || turnos[turnos.length - 1];
        const L = textos[lang === 'en' ? 'en' : 'es'], quien = L[tu[1]] || tu[1];
        const etiqueta = (tu[0] === 'P' ? L['Preguntas'] : tu[0]) + ' · ' + quien;
        return [txt, etiqueta, {width: Math.min(100, 100 * s / total) + '%'}, st.t0 ? '❚❚' : '▶', r < 0 ? 'fuera' : ''];
    }""",
    Output('crono-tiempo', 'children'), Output('crono-turno', 'children'), Output('crono-barra', 'style'), Output('crono-play', 'children'), Output('crono-tiempo', 'className'),
    Input('crono-tick', 'n_intervals'), Input('crono-estado', 'data'), State('lang', 'data'))

clientside_callback("function(n, v){ return n ? !v : v; }", Output('crono-visible', 'data', allow_duplicate=True), Input('crono-mostrar', 'n_clicks'), State('crono-visible', 'data'),
                    prevent_initial_call=True)
clientside_callback("function(n){ return false; }", Output('crono-visible', 'data', allow_duplicate=True), Input('crono-cerrar', 'n_clicks'), prevent_initial_call=True)
clientside_callback("function(v){ return v ? 'crono' : 'crono oculto'; }", Output('crono', 'className'), Input('crono-visible', 'data'))
