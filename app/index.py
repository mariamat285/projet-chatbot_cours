import json
import faiss

from app.config import DOSSIER_DONNEES, FICHIER_INDEX, FICHIER_MORCEAUX
from app.llm import calculer_embeddings


def construire_index(morceaux: list[dict]) -> None:
    """Calcule les vecteurs des morceaux et les range dans un index FAISS."""
    vecteurs = calculer_embeddings([m["texte"] for m in morceaux])
    index = faiss.IndexFlatIP(vecteurs.shape[1]) # produit scalaire = similarité cosinus
    index.add(vecteurs)
    DOSSIER_DONNEES.mkdir(exist_ok=True)
    faiss.write_index(index, str(FICHIER_INDEX))
    FICHIER_MORCEAUX.write_text(json.dumps(morceaux, ensure_ascii=False), encoding="utf-8")

class BaseVectorielle:
    """Charge l'index une seule fois et répond aux recherches."""
    def __init__(self):
        self.index = faiss.read_index(str(FICHIER_INDEX))
        self.morceaux = json.loads(FICHIER_MORCEAUX.read_text(encoding="utf-8"))

    def rechercher(self, question: str, k: int) -> list[dict]:
        vecteur = calculer_embeddings([question])
        scores, positions = self.index.search(vecteur, k)
        resultats = []
        for score, position in zip(scores[0], positions[0]):
            if position == -1: # moins de k morceaux dans l'index
                continue
            morceau = dict(self.morceaux[position])
            morceau["score"] = round(float(score), 3)
            resultats.append(morceau)
        return resultats


















    