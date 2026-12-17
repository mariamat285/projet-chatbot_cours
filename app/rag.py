from app.config import NB_RESULTATS
from app.index import BaseVectorielle
from app.llm import generer_reponse

CONSIGNE = (
    "Tu es l'assistant des étudiants de la classe. "
    "Réponds en français, uniquement à partir des extraits de cours fournis. "
    "Si la réponse n'est pas dans les extraits, dis : "
    "« Je ne trouve pas cette information dans les cours. » "
    "Termine en citant les sources entre crochets, par exemple [cours.pdf, page 3]."
)

def repondre(base: BaseVectorielle, question: str) -> dict:
# 1. Retrouver les morceaux de cours les plus proches de la question
    extraits = base.rechercher(question, NB_RESULTATS)
# 2. Construire le contexte à donner à Llama
    contexte = "\n\n".join(
        f"[{e['source']}, page {e['page']}]\n{e['texte']}" for e in extraits
    )
    messages = [
    {"role": "system", "content": CONSIGNE},
    {"role": "user", "content": f"Extraits de cours :\n{contexte}\n\nQuestion : {question}"},
    ]

# 3. Demander à Llama de rédiger la réponse
    texte = generer_reponse(messages)
    return {"reponse": texte, "sources": extraits}
