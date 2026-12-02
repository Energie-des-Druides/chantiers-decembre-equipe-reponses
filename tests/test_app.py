"""Tests des routes avec des modèles minuscules et un LLM simulé : aucune donnée réelle, aucun appel réseau."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    import joblib
    from fastapi.testclient import TestClient
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    from service import app as service_app
except ImportError:  # httpx / fastapi absents : les tests de routes sont ignorés
    service_app = None

TEXTES = ["facture trop elevee", "facture erreur montant", "coupure de courant", "panne de courant"]


def petit_modele(etiquettes):
    return make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(TEXTES, etiquettes)


@unittest.skipIf(service_app is None, "fastapi ou httpx non installé")
class RoutesTests(unittest.TestCase):
    def setUp(self):
        self.dossier = Path(tempfile.mkdtemp())
        joblib.dump(petit_modele(["facturation", "facturation", "panne", "panne"]),
                    self.dossier / "categorie.joblib")
        joblib.dump(petit_modele(["basse", "basse", "haute", "haute"]),
                    self.dossier / "urgence.joblib")
        fiches = self.dossier / "fiches.json"
        fiches.write_text(json.dumps([
            {"fiche_id": "KB-100", "contenu": "Pour contester une facture, répondez au courrier de facturation."},
        ]), encoding="utf-8")
        service_app.DOSSIER_MODELES = self.dossier
        service_app.FICHIER_FICHES = fiches
        service_app.JOURNAL = self.dossier / "appels.jsonl"
        service_app.etat = service_app.Etat()
        self.appels_llm = []

        def faux_llm(messages):
            self.appels_llm.append(messages)
            return "Brouillon simulé", 120

        service_app.appeler_llm = faux_llm
        service_app.charger()
        self.client = TestClient(service_app.app)

    def test_sante_ok_puis_503_sans_modeles(self):
        reponse = self.client.get("/sante")
        self.assertEqual(reponse.status_code, 200)
        self.assertEqual(reponse.json()["fiches"], 1)
        service_app.etat = service_app.Etat()
        self.assertEqual(self.client.get("/sante").status_code, 503)

    def test_classer_renvoie_categorie_urgence_et_confiance(self):
        corps = self.client.post("/classer", json={"objet": "facture", "texte": "montant trop élevé"}).json()
        self.assertEqual(corps["categorie"], "facturation")
        self.assertEqual(corps["urgence"], "basse")
        self.assertTrue(0 < corps["confiance_categorie"] <= 1)

    def test_repondre_est_un_brouillon_a_valider_avec_fiche(self):
        corps = self.client.post(
            "/repondre", json={"objet": "contester facture", "texte": "je veux contester ma facture"}
        ).json()
        self.assertEqual(corps["statut"], "a_valider")
        self.assertEqual(corps["fiches_utilisees"], ["KB-100"])
        self.assertEqual(len(self.appels_llm), 1)

    def test_sans_fiche_pertinente_pas_d_appel_llm(self):
        corps = self.client.post("/repondre", json={"objet": "zzz", "texte": "qqq www"}).json()
        self.assertEqual(corps["statut"], "a_traiter_par_un_conseiller")
        self.assertEqual(self.appels_llm, [])

    def test_stats_comptent_jetons_et_cout(self):
        self.client.post("/repondre", json={"texte": "contester ma facture"})
        stats = self.client.get("/stats").json()
        self.assertEqual(stats["reponses"], 1)
        self.assertEqual(stats["jetons"], 120)
        self.assertIn("categorie", stats["confiance_mediane"])

    def test_le_journal_ne_contient_pas_le_texte_du_ticket(self):
        self.client.post("/classer", json={"texte": "TEXTE-SECRET-DU-CLIENT"})
        self.assertNotIn("TEXTE-SECRET", service_app.JOURNAL.read_text(encoding="utf-8"))

    def test_le_journal_des_appels_llm_suit_la_regle_10_de_la_charte(self):
        self.client.post("/repondre", json={"texte": "contester ma facture"})
        ligne = json.loads(service_app.JOURNAL.read_text(encoding="utf-8").splitlines()[-1])
        for champ in ("t", "modele", "caracteres_envoyes", "caracteres_recus", "duree_ms", "jetons", "cout_usd"):
            self.assertIn(champ, ligne)
        self.assertTrue(ligne["appel_llm"])
        self.assertGreater(ligne["caracteres_envoyes"], 0)

    def test_llm_en_panne_renvoie_502(self):
        def casse(_messages):
            raise RuntimeError("boom")

        service_app.appeler_llm = casse
        reponse = self.client.post("/repondre", json={"texte": "contester ma facture"})
        self.assertEqual(reponse.status_code, 502)
        self.assertEqual(self.client.get("/stats").json()["erreurs_llm"], 1)


if __name__ == "__main__":
    unittest.main()
