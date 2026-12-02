select fiche_id
from {{ ref('fiches_publiables') }}
where diffusion <> 'client'
   or statut <> 'en_vigueur'
