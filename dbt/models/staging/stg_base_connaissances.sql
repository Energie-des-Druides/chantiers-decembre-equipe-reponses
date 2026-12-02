select
    doc ->> '$.id'          as fiche_id,
    doc ->> '$.diffusion'   as diffusion,
    doc ->> '$.statut'      as statut,
    doc ->> '$.version'     as version,
    doc ->> '$.contenu'     as contenu
from {{ source('raw', 'base_connaissances') }}
