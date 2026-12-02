select m.ticket_id
from {{ ref('tickets_a_traiter') }} m
join {{ ref('stg_tickets') }} s using (ticket_id)
where s.statut <> 'nouveau'
   or coalesce(s.est_test, false)
