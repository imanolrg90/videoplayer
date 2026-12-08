# LocalTube

LocalTube indexa carpetas de vídeo y permite explorarlas y reproducirlas desde
el navegador. Cada subcarpeta de primer nivel se muestra como un canal.

## Inicio

Se necesita Python 3.10 o posterior. FFmpeg y FFprobe son necesarios para
generar miniaturas, obtener duraciones y convertir al vuelo formatos y códecs
que el navegador no puede reproducir directamente. Se indexan, entre otros,
`.vid`, `.mkv`, `.flv`, `.avi`, `.mov`, `.ts`, `.vob`, `.ogv` y `.wmv`.
La reproducción de formatos no compatibles requiere FFmpeg; un archivo dañado,
cifrado o no reconocido por FFmpeg no se puede convertir. La aplicación principal
usa la biblioteca estándar de Python;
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

- En **Repetidos**, los vídeos con el mismo SHA-256 se comprueban de nuevo y
  se envían automáticamente a la papelera, conservando la copia con la fecha
  de modificación más antigua (y, en caso de empate, la primera por ruta).
  Se eliminan durante el análisis, una vez comprobados los archivos del mismo
  tamaño, sin esperar a que termine toda la biblioteca.
  Se transfieren el historial, Cheers, Hype, marcas y listas a la copia restante.
  Si la copia más antigua aún no está indexada y otra sí lo está, se aplaza
  el borrado y se muestra un aviso hasta que pueda transferirse el historial.
  Los vídeos con fragmentos coincidentes y las fotos se siguen revisando manualmente.
- En **Repetidos** puedes guardar entre 1 y 32 hilos para el análisis. Por
  defecto son 4; el cambio se aplica en la siguiente pasada y se conserva al
  reiniciar. La variable `LOCALTUBE_DUP_WORKERS` sigue definiendo el valor
  inicial (también entre 1 y 32) si todavía no has guardado uno desde la página.
- El control de resolución de la barra superior alterna con cada clic entre
  **1080p+**, **4K+** y sin filtro. El modo 1080p+ exige que la dimensión menor
  sea de al menos 1080 píxeles; el modo 4K+, de al menos 2160. También incluye
  vídeos verticales y resoluciones superiores. Se combina con los demás filtros
  y se recuerda en el navegador. Los vídeos sin resolución conocida quedan
  ocultos hasta que LocalTube obtenga sus dimensiones con FFprobe.
- El filtro se aplica al catálogo, las búsquedas, las recomendaciones, los
  vídeos aleatorios, los Cheers, las listas guardadas y Splits. En Splits se
  omiten también las fotos y los vídeos que aún no estén indexados. Las listas
  guardadas no se modifican: desactiva el filtro para ver todas sus entradas o
  cambiar su orden. La cola que ya se esté reproduciendo no cambia; inicia la
  lista de nuevo para aplicar el filtro. Los enlaces directos siguen abriendo
  el vídeo solicitado y las estadísticas y el inventario de duplicados siguen
  mostrando toda la biblioteca.
- **Recomendados para borrar**, debajo de **Aleatorio** en el menú, sugiere
  vídeos marcados con **No me gusta** o reproducidos menos del 10 % (hasta 60 s
  vistos); la señal de baja reproducción no incluye vídeos con otros indicios
  de interés, como un Me gusta, un «Ver más tarde», un Cheer o un Hype. Es una
  lista orientativa: no elimina archivos. Puedes borrarlos desde el menú **⋮**
  de cada vídeo, con confirmación.
- **Filtrado**, justo debajo, combina rangos de visualizaciones, tiempo visto,
  duración, Bits, Hype, Cheers, Me gusta, tamaño y resolución; también permite
  filtrar por canal, texto, fechas de modificación o reproducción, extensión,
  progreso guardado, estado de reproducción y tipos de Cheer (cualquiera o
  todos los seleccionados). El panel de filtros se puede plegar; los resultados
  muestran cuántos vídeos coinciden y el total del catálogo. Cada resultado
  tiene un botón de papelera que lo envía directamente a la papelera del sistema,
  sin confirmación.
- Usa el botón **☀ / ☾** de la barra superior para alternar entre el tema claro
  y el oscuro. El oscuro es el predeterminado; el navegador recuerda tu elección.
- La **chincheta** junto al botón de tema mantiene visible y utilizable la
  línea de tiempo aunque se oculten los demás controles del reproductor.
  Pulsa de nuevo para volver a ocultarla automáticamente. La preferencia se guarda.
- Al pasar el ratón por la línea de tiempo, aparece una miniatura del segundo
  señalado sin mover la reproducción. El tiempo sigue al cursor al instante y
  la última miniatura permanece visible mientras se carga la siguiente. Si no
  se puede extraer ningún fotograma, solo se muestra el tiempo.
- El botón de **salto inteligente**, junto a la chincheta, cambia la tecla **R**:
  combina tramos poco vistos con zonas donde se concentran los Cheers de otros
  vídeos, según su porcentaje de duración. Elige esas zonas con un 50 % de
  probabilidad, un segundo aleatorio con un 25 % y tramos poco vistos con el
  25 % restante; si no hay Cheers utilizables, explora tramos poco vistos.
  Si pulsas **R** varias veces seguidas desde una misma zona,
  por ejemplo al principio, deja de priorizarla y explora otras partes aunque
  estén algo más vistas. Esa señal se debilita con el tiempo y no se guarda.
  Al desactivarlo, **R** vuelve al salto aleatorio. La preferencia se guarda.
- **C+** filtra los vídeos por las extensiones que se intentan reproducir
  directamente: `.mp4`, `.m4v`, `.mov` y `.webm`. No comprueba los códecs:
  algunos archivos todavía pueden necesitar conversión. El filtro afecta a
  las selecciones nuevas, sin modificar una lista que ya se esté reproduciendo.

- En **Mis listas** puedes crear listas vacías, cambiarles el nombre, ordenar o
  quitar vídeos y eliminar la lista sin borrar sus archivos. Las listas se
  guardan en la base de datos de LocalTube.
- Añade un vídeo desde su menú **⋮** o desde **Lista** en el reproductor. En la
  página de un canal, **Añadir a lista** incorpora todos sus vídeos actuales,
  incluidos los asociados, sin aplicar los filtros activos ni duplicar vídeos
  que ya estuvieran en la lista. Los vídeos que se añadan al canal más adelante
  no se incorporan automáticamente.
- Puedes reproducir la lista completa o empezar por un vídeo concreto. La
  reproducción respeta el orden y termina al agotarla. Los vídeos que hayan
  desaparecido temporalmente permanecen en la lista como no disponibles y se
  omiten al reproducir; puedes quitarlos o esperar a que reaparezcan.
- **Reproducir todo** crea una lista completa del canal con los filtros
  actuales y termina al agotarla.
- **Ver mejores momentos**, dentro de un canal, permite elegir los segundos
  por fragmento (20 por defecto). Con los filtros actuales, selecciona los
  50 momentos más vistos de todo el canal, con un máximo de uno por vídeo
  (su tramo más visto), y los reproduce en orden aleatorio, sin repetir vídeos
  ni salir de la lista. Si hay menos de 50 vídeos con visionados, avisa y reproduce solo
  los disponibles, sin rellenar con tramos nunca vistos. El historial divide
  cada vídeo en 100 tramos: cada fragmento empieza al inicio de su tramo, sin precisión de
  segundo. Si acaba el vídeo antes, pasa al siguiente momento; al terminar
  la lista se detiene. El cambio automático de Cheers no interrumpe este modo.
  Sobre el vídeo se muestra la cuenta atrás hasta el siguiente momento.
  **Esc** (o **N**) la detiene o reanuda sin pausar el vídeo; al reanudar,
  continúa con los segundos pendientes. Con una ventana abierta, Esc sigue
  cerrándola sin cambiar la cuenta atrás.
- **Cambiar solo cada X s** elige Cheers de la lista que se está reproduciendo;
  si no hay coincidencias, no salta a vídeos externos. La cuenta atrás empieza
  cuando el vídeo comienza a reproducirse y no consume tiempo durante la carga,
  las pausas ni las esperas de búfer. **Esc** (o **N**) detiene
  o reanuda la cuenta atrás; con una ventana abierta, Esc sigue cerrándola.
- Durante la reproducción, las teclas **0–9** añaden directamente el tipo de
  Cheer indicado en la barra, sin abrir la ventana con **C**. Ya no saltan a
  porcentajes del vídeo; siguen disponibles las flechas y los demás controles
  de navegación.
- Los **combos de Cheers** (ventana de la tecla C → *Editar combos*) agrupan
  dos o más tipos con un nombre. Puedes crear tantos combos como quieras; al
  aplicarlos se añade un Cheer de cada tipo en el mismo segundo. En *Editar
  combos* puedes asignar una tecla libre o elegir *Sin tecla*. El selector
  excluye los atajos existentes y las teclas de otros combos; las letras no
  distinguen mayúsculas. La tecla aplica el combo durante la reproducción o al
  Cheer nuevo en la ventana de C. Los botones muestran la tecla asignada y
  siguen disponibles aunque el combo no tenga tecla. En la línea de tiempo, si
  varios Cheers con tipo caen dentro de dos segundos, se muestra una sola
  etiqueta con el color del primero. Si hay un combo guardado que coincide
  con todo el grupo, se usa su nombre. Si no, se unen los nombres de los
  Cheers en orden cronológico, sin guardar un combo nuevo. Si se solapan
  etiquetas, la del combo tiene prioridad, sin ocultar las marcas en la línea.
- En multisplit cada reproductor mantiene su posición y coordina sus elecciones
  con el otro reproductor.
- En Splits (`tnsnames`), la papelera borra el elemento actual y avanza al
  siguiente. La tecla **B** hace lo mismo en el split bajo el ratón; si solo hay
  uno, no hace falta situar el ratón encima.
- Cada split muestra abajo a la izquierda un `.ico` aleatorio de la carpeta
  `photos` o `fotos` del elemento actual. Si no hay iconos, no aparece ninguno.
  Reinicia el servidor después de actualizar LocalTube para activar los iconos.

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
