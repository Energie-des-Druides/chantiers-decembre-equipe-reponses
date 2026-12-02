-- Les deux cibles peuvent exploiter des sous-ensembles différents des tickets clos.
select
    ticket_id,
    objet,
    texte,
    canal,
    categorie,
    urgence
from {{ ref('stg_tickets') }}
where statut = 'clos'
  and not coalesce(est_test, false)
  and (categorie is not null or urgence is not null)
