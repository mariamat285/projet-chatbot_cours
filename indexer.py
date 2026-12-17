from app.config import DOSSIER_COURS
from app.documents import preparer_morceaux
from app.index import construire_index

morceaux = preparer_morceaux(DOSSIER_COURS)
print(f"{len(morceaux)} morceaux trouvés dans {DOSSIER_COURS}/")
construire_index(morceaux)
print("Index FAISS enregistré dans donnees/")