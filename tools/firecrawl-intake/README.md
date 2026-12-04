# Firecrawl intake para Nightfall Zero

Firecrawl aporta Markdown para fuentes HTML registradas. El archivador de F3 guarda
el HTML original con sus controles de robots, redirecciones, host, tamaño y frecuencia.
Conserva los adaptadores especializados para fuentes estructuradas y archivos fijados
por revisión.

## Importar una captura

Desde la raíz del proyecto, con el paquete instalado y una fuente HTML registrada
en `data/registry/sources.yaml`:

```sh
mkdir -p data/f3/firecrawl
python -m scripts.f3_firecrawl archive "$SOURCE_ID" "$URL"
(cd tools/firecrawl-intake && go run . -source-id "$SOURCE_ID") \
  < data/f3/firecrawl/capture.json > data/f3/firecrawl/intake.jsonl
python -m scripts.f3_firecrawl import data/f3/firecrawl/intake.jsonl \
  data/f3/firecrawl/evidence.json
```

`capture.json` es una respuesta de Firecrawl previamente guardada. El comando Go
conserva el Markdown y los hashes de la respuesta y del texto. Antes de importar,
una persona compara el Markdown con el HTML archivado y documenta la revisión en
`evidence.json`. Sus campos son `raw_sha256`, `text_sha256`, `domain`, `title`,
`family_key`, `publication_date`, `author`, `revision`, `license_id`, `language`,
`attribution`, `rights_evidence` y `authorship_evidence` (listas de referencias),
y `extraction_evidence` (quién revisó la correspondencia y dónde quedó registrada).
El importador valida los hashes, la fuente y el par de URLs. Registra señales de
datos personales y derechos de terceros antes de escribir el candidato.

## Del candidato al entrenamiento

Ejecuta el procesamiento F3 con el corpus histórico completo como referencia
para calidad, duplicados, familias y fugas entre particiones. Para una ampliación
con referencia fija a F3-A, usa `python -m scripts.f3b_process --tag <versión>`
tras restaurar y verificar la referencia de Hugging Face. Una vez que el
candidato supera esas comprobaciones, el flujo de F3 exige decisión humana,
regla firmada y snapshot congelado. Los archivos locales de intake quedan
bajo `data/f3/`, que Git ignora.

Publica cada versión aprobada en [ferxalb/nightfall-zero-corpus].
El flujo de publicación exige que el repositorio sea privado. Los entrenamientos
Genesis consumen snapshots congelados. Registra el commit de Hugging Face, el ID
del snapshot y el tokenizer correspondiente para cada corrida.

[ferxalb/nightfall-zero-corpus]: https://huggingface.co/datasets/ferxalb/nightfall-zero-corpus
