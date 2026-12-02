import unittest

from service.texte import texte_ticket


class TexteTicketTests(unittest.TestCase):
    def test_assemble_canal_objet_et_texte(self):
        self.assertEqual(
            texte_ticket("email", "Facture", "Je conteste le montant."),
            "email\nFacture\nJe conteste le montant.",
        )

    def test_ignore_valeurs_vides_et_nulles(self):
        self.assertEqual(texte_ticket(" email ", None, "  "), "email")


if __name__ == "__main__":
    unittest.main()
