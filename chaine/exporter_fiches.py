"""Exporte marts.fiches_publiables en JSON pour le service (qui ne lit jamais DuckDB).

    python chaine/exporter_fiches.py

Applique en plus du filtre dbt (client + en_vigueur) l'écartement des fiches relues à la main
et le retrait des commentaires HTML : voir service/fiches.py et registre.md.
"""

import json
from pathlib import Path

from druides import lire
from service.fiches import FICHES_ECARTEES, preparer_fiches

DESTINATION = Path("service/donnees/fiches_publiables.json")


def main():
    brutes = lire("select fiche_id, contenu from marts.fiches_publiables order by fiche_id")
    fiches = preparer_fiches(brutes.to_dict("records"))
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(fiches, ensure_ascii=False, indent=1), encoding="utf-8")
    ecartees = sorted(set(FICHES_ECARTEES) & set(brutes["fiche_id"]))
    print(f"{len(brutes)} fiches publiables, {len(fiches)} exportées dans {DESTINATION}")
    print(f"écartées après relecture : {', '.join(ecartees) or 'aucune'}")


if __name__ == "__main__":
    main()
