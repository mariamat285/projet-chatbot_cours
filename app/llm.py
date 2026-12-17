import httpx
import numpy as np

from app.config import OLLAMA_URL, MODELE_LLM, MODELE_EMBEDDING

def calculer_embeddings(textes: list[str], taille_paquet: int = 16) -> np.ndarray:
    """Transforme une liste de textes en vecteurs, par paquets de 16 textes."""
    tous = []
    for debut in range(0, len(textes), taille_paquet):
        paquet = textes[debut:debut + taille_paquet]
        reponse = httpx.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": MODELE_EMBEDDING, "input": paquet},
            timeout=600,
        )
        reponse.raise_for_status()
        tous.extend(reponse.json()["embeddings"])
        if len(textes) > taille_paquet:
            print(f"  {min(debut + taille_paquet, len(textes))}/{len(textes)} morceaux vectorisés")
    vecteurs = np.array(tous, dtype="float32")
    # On normalise : chaque vecteur a une longueur 1 (utile pour FAISS)
    vecteurs /= np.linalg.norm(vecteurs, axis=1, keepdims=True)
    return vecteurs

  
def generer_reponse(messages: list[dict]) -> str:
    """Envoie la conversation à Llama et renvoie sa réponse."""
    reponse = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": MODELE_LLM, "messages": messages, "stream": False,
        "options": {"temperature": 0.2}},
        timeout=300,
     )
    reponse.raise_for_status()
    return reponse.json()["message"]["content"]
