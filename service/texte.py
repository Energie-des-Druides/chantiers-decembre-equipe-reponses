def texte_ticket(canal: str | None, objet: str | None, texte: str | None) -> str:
    """Construit les mêmes entrées textuelles pour l'entraînement et le service."""
    valeurs = []
    for valeur in (canal, objet, texte):
        if valeur is not None and valeur.strip():
            valeurs.append(valeur.strip())
    return "\n".join(valeurs)
