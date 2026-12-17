from pathlib import Path

# les PDF des cours
DOSSIER_COURS = Path("cours")  
# l'index FAISS et les morceaux
DOSSIER_DONNEES = Path("donnees")
FICHIER_INDEX = DOSSIER_DONNEES / "index.faiss"
FICHIER_MORCEAUX = DOSSIER_DONNEES / "morceaux.json"

# URL de ollama
OLLAMA_URL = "http://localhost:11434"
# Llama 3.2, 3 milliards de paramètres
MODELE_LLM = "llama3.2" 
# modèle d'embeddings multilingue
MODELE_EMBEDDING = "bge-m3" 

# caractères par morceau
TAILLE_MORCEAU = 800 
# caractères partagés entre deux morceaux
CHEVAUCHEMENT = 150 
# nombre de morceaux donnés à Llama
NB_RESULTATS = 4
