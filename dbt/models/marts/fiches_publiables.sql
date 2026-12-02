-- Ne garder que les fiches destinées aux clients et actuellement en vigueur.
select
    fiche_id,
    diffusion,
    statut,
    version,
    contenu
from {{ ref('stg_base_connaissances') }}
where diffusion = 'client'
  and statut = 'en_vigueur'
