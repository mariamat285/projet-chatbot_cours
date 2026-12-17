from pathlib import Path
from pypdf import PdfReader
from app.config import TAILLE_MORCEAU, CHEVAUCHEMENT

def lire_pdf(chemin: Path) -> list[dict]:
    """Renvoie le texte de chaque page d'un PDF."""
    lecteur = PdfReader(chemin)
    pages = []
    for numero, page in enumerate(lecteur.pages, start = 1):
        texte = page.extract_text() or ""
        if texte.strip():
            pages.append({"source": chemin.name, "page": numero, "texte": texte})
    return pages

def decouper(texte: str) -> list[str]:
    """Découpe un texte en morceaux qui se chevauchent."""
    texte = " ".join(texte.split()) # supprime les espaces en trop
    morceaux = []
    debut = 0
    while debut < len(texte):
        fin = debut + TAILLE_MORCEAU
        morceaux.append(texte[debut:fin])
        if fin >= len(texte):
            break
        debut = fin - CHEVAUCHEMENT
    return morceaux

def preparer_morceaux(dossier: Path) -> list[dict]:
    """Lit tous les PDF d'un dossier et renvoie la liste des morceaux."""
    morceaux = []
    for chemin in sorted(dossier.glob("*.pdf")):
        for page in lire_pdf(chemin):
            for texte in decouper(page["texte"]):
                morceaux.append({"source": page["source"], "page": page["page"], "texte": texte})
    return morceaux
