select m.ticket_id
from {{ ref('tickets_entrainement') }} m
join {{ ref('stg_tickets') }} s using (ticket_id)
where s.statut <> 'clos'
   or coalesce(s.est_test, false)
   or (s.categorie is null and s.urgence is null)
