# LocalTube

LocalTube indexa carpetas de vídeo y permite explorarlas y reproducirlas desde
el navegador. Cada subcarpeta de primer nivel se muestra como un canal.

## Inicio

Se necesita Python 3.10 o posterior. FFmpeg y FFprobe son necesarios para
generar miniaturas, obtener duraciones y convertir formatos no compatibles con
el navegador. La aplicación principal usa la biblioteca estándar de Python;
el análisis inteligente opcional de iconos requiere Pillow, NumPy y DeepFace.

En Windows se puede usar el lanzador:

```bat
scripts\localtube.cmd --root "D:\Videos"
```

O ejecutar directamente:

```bat
py -3.10 localtube.py --root "D:\Videos" --root "E:\MasVideos"
```

La dirección predeterminada es `http://localhost:5010`; `--port` permite
cambiar el puerto. Si se omite `--root`, se utilizan las rutas predeterminadas
definidas en `localtube.py`. La opción `--lan` expone el servidor a la red
sin autenticación: utilízala solo en redes de confianza.

La base de datos, miniaturas y demás datos de ejecución se guardan en
`localtube_data\`. Este directorio es local y no se incluye en Git.

## Listas y reproducción

- **Reproducir todo** crea una lista completa del canal con los filtros
  actuales y termina al agotarla.
- **Cambiar solo cada X s** elige Cheers de la lista que se está reproduciendo;
  si no hay coincidencias, no salta a vídeos externos.
- En multisplit cada reproductor mantiene su posición y coordina sus elecciones
  con el otro reproductor.

## Organización y pruebas

`localtube.py` conserva la configuración y la interfaz del servidor;
`localtube_services\` agrupa los servicios de biblioteca, consultas,
duplicados, iconos, splits y HTTP. `localtube_ui\pages\` contiene las páginas,
y `localtube_ui\player\` los componentes del reproductor.

Para ejecutar las pruebas:

```bat
py -3.10 -m unittest discover -s tests -p "test_*.py" -q
```

Las pruebas de interfaz utilizan Chrome, Chromium o Edge en modo headless y
se omiten cuando no se encuentra ninguno de estos navegadores.
