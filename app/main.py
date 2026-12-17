from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.config import FICHIER_INDEX
from app.index import BaseVectorielle
from app.rag import repondre

etat = {}

@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    # Au démarrage : on charge l'index une seule fois
    if FICHIER_INDEX.exists():
        etat["base"] = BaseVectorielle()
    yield
    etat.clear()

app = FastAPI(title="Chatbot des cours", lifespan=cycle_de_vie)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)

class Source(BaseModel):
    source: str
    page: int
    texte: str
    score: float
class Reponse(BaseModel):
    reponse: str
    sources: list[Source]

@app.get("/")
def accueil():
    return {"message": "Chatbot des cours : envoie ta question sur POST /questions"}

@app.get("/sante")
def sante():
    return {"index_charge": "base" in etat}

@app.post("/questions", response_model=Reponse)
def poser_question(q: Question):
    if "base" not in etat:
        raise HTTPException(status_code=503, detail="Index absent : lance d'abord python indexer.py")
    return repondre(etat["base"], q.question)