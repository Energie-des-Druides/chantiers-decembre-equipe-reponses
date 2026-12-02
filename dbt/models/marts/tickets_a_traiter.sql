-- Les tickets nouveaux non synthétiques, sans leurs étiquettes pour éviter toute fuite.
select
    ticket_id,
    date_creation_utc,
    canal,
    objet,
    texte
from {{ ref('stg_tickets') }}
where statut = 'nouveau'
  and not coalesce(est_test, false)
