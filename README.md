# Asistente para preparar defensas de proyectos

CLI local con tres rutas: revisión del guion, comparación de versiones y simulación de defensa. Usa Gemma 3 4B en Ollama, aunque la opción --model permite cambiar a otro modelo local de pesos abiertos.

## 1. Instalación y ejecución en Windows

Con Python 3.11 o 3.12 y Ollama instalados, abre PowerShell dentro de la carpeta descomprimida y ejecuta:

~~~powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull gemma3:4b
.\.venv\Scripts\python.exe -m src.app --demo
~~~

Si Python no logra conectarse a Ollama, abre la aplicación y vuelve a ejecutar la última línea.
Si Ollama interrumpe una generación por repetición, el mensaje indica si ocurrió
en router, review, compare, mock_defense o repair. Verifica la versión con
ollama --version y prueba primero una respuesta corta con ollama run gemma3:4b "Responde solo OK".
La generación del agente usa un esquema JSON, un máximo de 768 tokens y una penalización
de repetición de 1.15. Para comparar los experimentos, conserva estos ajustes en todas las corridas.

## 2. Demo en una sola sesión

Escribe en el mismo terminal:

1. Revisa el guion y contrasta el resultado de las pruebas con el informe.
2. /demo-v2
3. Compara las versiones y dime qué corregí y qué sigue pendiente.
4. Hazme una pregunta de defensa sobre la quinta prueba.
5. /salir

Con tus archivos, ejecuta el programa con --informe y --guion. También admite --rubrica y --diapositivas. Los archivos admitidos son TXT en UTF-8 y PDF con texto seleccionable. Para cargar una revisión, usa /version "ruta/al/nuevo_guion.txt".

## 3. Orden para leer y modificar el código

| Orden | Ruta | Contenido |
|---|---|---|
| 1 | data/demo/ | Documentos sintéticos con versiones de prueba. |
| 2 | src/tools.py | Lectura de archivos, recuperación TF-IDF y validación literal de citas. |
| 3 | src/prompts.py | Plantillas por ruta y variantes del router. |
| 4 | src/chains.py | Esquemas Pydantic, modelos, LCEL y ramas paralelas. |
| 5 | src/graph.py | Estado, router, RAG, reintento y memoria por sesión. |
| 6 | src/app.py | Interfaz de terminal. |
| 7 | eval/ | Los 15 casos, ejecución de E1–E3 y prueba controlada del grafo. |
| 8 | report/ | Guía para completar el artículo y registro inicial de IA. |

El RAG recupera fragmentos locales antes de generar. El verificador confirma que cada hallazgo cite texto de esos fragmentos. Tras un reintento, el agente omite los hallazgos que siguen siendo inválidos. La cita literal comprueba procedencia. La relación entre la cita y el hallazgo se evalúa manualmente. La memoria conserva el historial mientras el programa sigue abierto. Cada ruta restringe sus tipos de salida y el verificador rechaza los hallazgos de otra ruta antes de reintentar. En la comparación, el modelo elige los IDs de los pasajes de cada versión y Python incorpora el texto literal. Las preguntas de seguimiento reciben el asunto pendiente de la comparación anterior, incluso si esa comparación terminó sin hallazgos.

Los proyectos breves producen las mejores pruebas iniciales. La recuperación TF-IDF depende de coincidencias de términos y el límite de fragmentos por documento puede dejar contenido fuera.

## 4. Evaluación

~~~powershell
.\.venv\Scripts\python.exe -m eval.smoke_test
.\.venv\Scripts\python.exe -m eval.experiments e1
.\.venv\Scripts\python.exe -m eval.experiments e2
.\.venv\Scripts\python.exe -m eval.experiments e3
~~~

La prueba controlada usa salidas simuladas para comprobar las rutas, la memoria y el caso de la cita inválida. E1–E3 hacen llamadas reales a Ollama y guardan CSV y JSON en eval/results/. Agrega --case REV01 a cualquiera de los experimentos para probar primero con una sola solicitud. Usa una carpeta de salida distinta con --out si necesitas conservar una corrida previa.

- **E1:** compara tres configuraciones del router en tres repeticiones. Registra exactitud, consistencia y latencia.
- **E2:** compara zero-shot, few-shot y CoT con el mismo modelo y parámetros. Registra exactitud y latencia.
- **E3:** compara una cadena simple y el grafo usando los mismos documentos y solicitudes. Registra latencia y llamadas del caso completo, incluidos turnos de preparación. Completa manual_success con 1 si cumple el criterio y cita evidencia pertinente, o 0 si falla. Agrega el motivo en manual_notes. La tasa de éxito es la suma de los éxitos dividida entre 15 para cada diseño.

Consulta report/README.md para la organización del artículo. Para documentar la traza controlada en PowerShell, ejecuta el smoke test seguido de | Tee-Object -FilePath .\report\debug_trace.txt.
