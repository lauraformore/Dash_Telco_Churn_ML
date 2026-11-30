"""Bot de la sustentación: mantiene despierto y precalentado el Dash publicado en Render.

El plan gratuito de Render apaga el servicio tras 15 minutos sin visitas; la siguiente visita tarda en arrancar y la
primera predicción carga los 12 modelos. Este bot visita /calentar cada pocos minutos: el servicio no se duerme y deja
listos los modelos, la predicción del cliente de demostración y las tablas pesadas.

Uso (déjalo corriendo en una terminal desde unos 20 minutos antes hasta el final de la sustentación):

    python scripts/bot_sustentacion.py
    python scripts/bot_sustentacion.py --url http://localhost:8050 --cada 120

Solo usa la biblioteca estándar. Se detiene con Ctrl + C.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

URL = 'https://dash-telco-churn-ml.onrender.com'


def visitar(url, espera=90):
    """GET a /calentar; devuelve (segundos, respuesta JSON) o lanza la excepción de red."""
    t0 = time.perf_counter()
    req = urllib.request.Request(url.rstrip('/') + '/calentar', headers={'User-Agent': 'bot-sustentacion'})
    with urllib.request.urlopen(req, timeout=espera) as r:
        datos = json.loads(r.read().decode('utf-8'))
    return time.perf_counter() - t0, datos


def main(argv=None):
    p = argparse.ArgumentParser(description='Mantiene despierto y precalentado el Dash durante la sustentación.')
    p.add_argument('--url', default=URL, help=f'dirección del Dash (por defecto {URL})')
    p.add_argument('--cada', type=int, default=240, help='segundos entre visitas (por defecto 240; Render se duerme a los 15 min)')
    p.add_argument('--una-vez', action='store_true', help='hace una sola visita y termina (útil para comprobar)')
    args = p.parse_args(argv)
    print(f'Bot de la sustentación · {args.url} · una visita cada {args.cada} s · Ctrl + C para detener', flush=True)
    while True:
        hora = datetime.now().strftime('%H:%M:%S')
        try:
            seg, d = visitar(args.url)
            estado = 'listo para presentar' if d.get('listo') else 'calentando modelos…'
            aviso = '  (arranque lento: el servicio estaba dormido)' if seg > 10 else ''
            print(f'[{hora}] {seg:5.1f} s · {estado}{aviso}', flush=True)
            if args.una_vez: return 0 if d.get('status') == 'ok' else 1
            espera = args.cada if d.get('listo') else 20          # mientras calienta, vuelve a mirar pronto
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            print(f'[{hora}] sin respuesta ({type(e).__name__}: {e}); reintento en 30 s', flush=True)
            if args.una_vez: return 1
            espera = 30
        try:
            time.sleep(espera)
        except KeyboardInterrupt:
            print('\nBot detenido.'); return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nBot detenido.'); sys.exit(0)
