
import numpy as np
from fastapi.testclient import TestClient

import app.index as index_module
import app.rag as rag_module


def faux_embeddings(textes):
    """
    Remplace Ollama par un faux système d'embeddings.
    Chaque texte est représenté par un vecteur de 64 dimensions.
    """

    vecteurs = np.zeros((len(textes), 64), dtype="float32")

    for i, texte in enumerate(textes):
        for mot in texte.lower().split():
            vecteurs[i, hash(mot) % 64] += 1

    # Normalisation des vecteurs
    vecteurs /= (
        np.linalg.norm(vecteurs, axis=1, keepdims=True) + 1e-9
    )

    return vecteurs


def test_question(tmp_path, monkeypatch):
    """
    Teste le fonctionnement de l'API RAG.
    """

    # 1. Remplacer le calcul réel des embeddings
    monkeypatch.setattr(
        index_module,
        "calculer_embeddings",
        faux_embeddings
    )

    # 2. Utiliser des fichiers temporaires
    monkeypatch.setattr(
        index_module,
        "DOSSIER_DONNEES",
        tmp_path
    )

    monkeypatch.setattr(
        index_module,
        "FICHIER_INDEX",
        tmp_path / "index.faiss"
    )

    monkeypatch.setattr(
        index_module,
        "FICHIER_MORCEAUX",
        tmp_path / "morceaux.json"
    )

    # 3. Simuler la génération de réponse du LLM
    monkeypatch.setattr(
        rag_module,
        "generer_reponse",
        lambda messages: "Réponse de test"
    )

    # 4. Construire un index avec deux documents
    index_module.construire_index([
        {
            "source": "fastapi.pdf",
            "page": 29,
            "texte": "uvicorn est un serveur ASGI"
        },
        {
            "source": "python.pdf",
            "page": 21,
            "texte": "les annotations de type en python"
        },
    ])

    # 5. Importer l'application FastAPI
    import app.main as main_module

    # 6. Indiquer le chemin du nouvel index
    monkeypatch.setattr(
        main_module,
        "FICHIER_INDEX",
        tmp_path / "index.faiss"
    )

    # 7. Tester l'API
    with TestClient(main_module.app) as client:

        # Test d'une question valide
        r = client.post(
            "/questions",
            json={
                "question": "c'est quoi uvicorn serveur"
            }
        )

        assert r.status_code == 200

        assert (
            r.json()["sources"][0]["source"]
            == "fastapi.pdf"
        )

        # Test d'une question trop courte
        r = client.post(
            "/questions",
            json={
                "question": "a"
            }
        )

        assert r.status_code == 422
