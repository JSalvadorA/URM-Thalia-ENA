# URM Thalia ENA

Este repositorio contiene una cadena reproducible en Python para reconstruir la
base limpia y los resultados estimados que acompanan la tesis de Talia a partir
de los archivos originales de la Encuesta Nacional Agropecuaria del INEI.

La idea es que otra persona pueda descargar los datos oficiales, colocar esos
archivos en una carpeta local y ejecutar una sola rutina para obtener las bases,
matrices, diagnosticos y tablas reproducibles. El repositorio no incluye datos
de encuesta, no modifica la carpeta de entrada y no depende de rutas de una
computadora especifica.

## Que necesita la persona usuaria

1. Python 3.11 o superior.
2. Los modulos oficiales de la Encuesta Nacional Agropecuaria usados por la
   tesis.
3. Una carpeta local con los archivos originales descargados. La carpeta puede
   contener ZIP originales, DTA extraidos o ambos.

Cuando existen ZIP y DTA extraidos para un mismo modulo, los scripts priorizan
el ZIP original. Si un ZIP no esta disponible para algun ano o modulo, se usa el
DTA extraido correspondiente.

## Estructura principal

```text
scripts/
  ejecutar_reproduccion.py
  01_construir_datos_limpios.py
  02_preparar_matrices_estimacion.py
  03_ejecutar_estimaciones.py
  04_construir_tablas_resultados.py

src/talia_ena_repro/
  utilidades.py
  datos.py
  estimacion.py
```

Los archivos de `scripts/` son las entradas citables. La carpeta `src/` contiene
funciones comunes para que los scripts sean mas pequenos, claros y faciles de
revisar.

## Instalacion

En Windows:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

En Linux o macOS:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Ejecucion completa

Si los datos estan en una carpeta llamada `data` dentro del repositorio:

```bash
python scripts/ejecutar_reproduccion.py --raiz-datos data --id-corrida reproduccion_local
```

Si los datos estan en otra carpeta local:

```bash
python scripts/ejecutar_reproduccion.py --raiz-datos "RUTA_A_LA_CARPETA_DE_DATOS" --id-corrida reproduccion_local
```

Las salidas se escriben en:

```text
outputs/<id-corrida>/
```

La carpeta `outputs/` esta excluida de Git porque contiene resultados
regenerables.

## Que reproduce cada script

| Script | Funcion |
| --- | --- |
| `scripts/ejecutar_reproduccion.py` | Ejecuta toda la cadena en orden. |
| `scripts/01_construir_datos_limpios.py` | Lee los archivos de encuesta y construye la base limpia. |
| `scripts/02_preparar_matrices_estimacion.py` | Prepara las matrices usadas en las estimaciones. |
| `scripts/03_ejecutar_estimaciones.py` | Ejecuta los modelos OLS y los diagnosticos de frontera estocastica. |
| `scripts/04_construir_tablas_resultados.py` | Construye tablas reproducibles para el Capitulo IV. |

## Limites de uso

Los scripts reconstruyen la data limpia, las matrices de estimacion, los modelos
OLS diagnosticos, los diagnosticos de frontera estocastica y las tablas
reproducibles usadas como soporte del Capitulo IV.

No escriben puntajes individuales de eficiencia tecnica, rankings de unidades,
brechas individuales ni conclusiones finales. Esos usos requieren una decision
metodologica separada y no forman parte de esta cadena publica.
