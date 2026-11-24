"""
Moteur sémantique : compare les réponses d'un utilisateur au référentiel de compétences
et aux descriptions de métiers.

Deux moteurs partagent exactement la même interface, ce qui permet de les échanger
dans le scoring (personne C), dans l'application (personne D) et dans l'évaluation :
- MoteurSBERT  : modèle principal, embeddings contextuels (sentence-transformers).
- MoteurTFIDF  : baseline lexicale, ne "voit" que les mots en commun.

Sorties principales (DataFrames pandas) :
- scores_competences(reponses) -> une ligne par compétence :
      CompetencyID, Competency, BlockID, BlockName, score, meilleure_phrase
- scores_metiers(reponses)     -> une ligne par métier :
      JobID, JobTitle, score_max, score_moyen
- matrice_similarite(reponses) -> phrases x compétences (pour les heatmaps)
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

try:  # import depuis le dépôt : from moteur_nlp.moteur import MoteurSBERT
    from .pretraitement import STOPWORDS_FR, nettoyer, pretraiter_reponses
except ImportError:  # exécution directe dans le dossier : python evaluation.py
    from pretraitement import STOPWORDS_FR, nettoyer, pretraiter_reponses

MODELE_DEFAUT = "paraphrase-multilingual-MiniLM-L12-v2"
COLONNES_COMPETENCES = ["CompetencyID", "Competency", "BlockID", "BlockName"]


# ---------------------------------------------------------------- chargement des données
def chemin_donnees(nom: str) -> Path:
    """Cherche le CSV dans moteur_nlp/data/ puis dans data/ à la racine du dépôt
    (dossier géré par la personne A) : un seul exemplaire des données dans le projet."""
    ici = Path(__file__).resolve().parent
    for dossier in (ici / "data", ici.parent / "data"):
        if (dossier / nom).exists():
            return dossier / nom
    raise FileNotFoundError(f"{nom} introuvable dans {ici / 'data'} ni {ici.parent / 'data'}")


def charger_competences(chemin: str | Path) -> pd.DataFrame:
    df = pd.read_csv(chemin, sep=";", dtype=str, encoding="utf-8").fillna("")
    manquantes = set(COLONNES_COMPETENCES) - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans {chemin} : {manquantes}")
    df["BlockID"] = df["BlockID"].astype(int)
    return df


def charger_metiers(chemin: str | Path) -> pd.DataFrame:
    df = pd.read_csv(chemin, sep=";", dtype=str, encoding="utf-8").fillna("")
    manquantes = {"JobID", "JobTitle", "Description"} - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans {chemin} : {manquantes}")
    return df


def textes_competences(df: pd.DataFrame, avec_mots_cles: bool = True) -> list[str]:
    """Texte encodé pour chaque compétence : la phrase, enrichie des mots-clés.
    Les mots-clés apportent les noms d'outils (Power BI, Airflow...) ; le sens général
    reste porté par la phrase, ce qui respecte l'exigence « pas uniquement des mots-clés »."""
    if avec_mots_cles and "Keywords" in df.columns:
        bruts = (df["Competency"] + ". " + df["Keywords"]).tolist()
    else:
        bruts = df["Competency"].tolist()
    return [nettoyer(t) for t in bruts]


def textes_metiers(df: pd.DataFrame) -> list[str]:
    return [nettoyer(f"{t}. {d}") for t, d in zip(df["JobTitle"], df["Description"])]


def _empreinte(textes: list[str], modele: str) -> str:
    """Empreinte du référentiel : si la personne A modifie un CSV, le cache .npy
    ne correspond plus et doit être recalculé (sinon : scores faux sans erreur visible)."""
    h = hashlib.sha1(modele.encode("utf-8"))
    for t in textes:
        h.update(b"\x00" + t.encode("utf-8"))
    return h.hexdigest()


def _normaliser(m: np.ndarray) -> np.ndarray:
    """Normalisation L2 : le cosinus devient un simple produit scalaire."""
    m = np.asarray(m, dtype=np.float32)
    normes = np.linalg.norm(m, axis=1, keepdims=True)
    normes[normes == 0] = 1.0
    return m / normes


# ---------------------------------------------------------------- interface commune
class MoteurBase:
    nom = "base"

    def __init__(self, competences: pd.DataFrame, metiers: pd.DataFrame | None = None,
                 avec_mots_cles: bool = True):
        self.competences = competences.reset_index(drop=True)
        self.metiers = metiers.reset_index(drop=True) if metiers is not None else None
        self.avec_mots_cles = avec_mots_cles
        self.textes_comp = textes_competences(self.competences, avec_mots_cles)
        self.textes_met = textes_metiers(self.metiers) if self.metiers is not None else []
        self.emb_comp = None
        self.emb_met = None

    # À implémenter par chaque moteur : textes déjà nettoyés -> vecteurs normalisés.
    def encoder(self, textes: list[str]):
        raise NotImplementedError

    @staticmethod
    def _cosinus(u, r) -> np.ndarray:
        m = u @ r.T
        return m.toarray() if sparse.issparse(m) else np.asarray(m)

    def similarites(self, phrases: list[str], cible: str = "competences") -> np.ndarray:
        """Matrice (n_phrases, n_cibles) des similarités cosinus."""
        ref = self.emb_comp if cible == "competences" else self.emb_met
        if ref is None:
            raise ValueError(f"Aucun référentiel chargé pour la cible '{cible}'.")
        return self._cosinus(self.encoder(phrases), ref)

    def scores_competences(self, reponses: str | Iterable[str]) -> pd.DataFrame:
        """Pour chaque compétence : meilleure similarité parmi toutes les phrases de
        l'utilisateur (max), et la phrase qui l'a produite (sert aux explications)."""
        phrases = pretraiter_reponses(reponses)
        df = self.competences[COLONNES_COMPETENCES].copy()
        if not phrases:
            df["score"], df["meilleure_phrase"] = 0.0, ""
            return df
        s = self.similarites(phrases)
        df["score"] = s.max(axis=0).astype(float)
        df["meilleure_phrase"] = [phrases[i] for i in s.argmax(axis=0)]
        return df.sort_values("score", ascending=False, ignore_index=True)

    def scores_metiers(self, reponses: str | Iterable[str]) -> pd.DataFrame:
        """Similarité directe entre les réponses et les descriptions de métiers
        (signal complémentaire au score par compétences)."""
        if self.metiers is None:
            raise ValueError("Moteur créé sans fichier métiers.")
        phrases = pretraiter_reponses(reponses)
        df = self.metiers[["JobID", "JobTitle"]].copy()
        if not phrases:
            df["score_max"], df["score_moyen"] = 0.0, 0.0
            return df
        s = self.similarites(phrases, cible="metiers")
        df["score_max"] = s.max(axis=0).astype(float)
        df["score_moyen"] = s.mean(axis=0).astype(float)
        return df.sort_values("score_max", ascending=False, ignore_index=True)

    def matrice_similarite(self, reponses: str | Iterable[str]) -> pd.DataFrame:
        """Phrases en lignes, CompetencyID en colonnes : base des cartes de similarité."""
        phrases = pretraiter_reponses(reponses)
        if not phrases:
            return pd.DataFrame(columns=self.competences["CompetencyID"])
        return pd.DataFrame(self.similarites(phrases), index=phrases,
                            columns=self.competences["CompetencyID"])

    def top_competences(self, texte: str, k: int = 3) -> pd.DataFrame:
        return self.scores_competences(texte).head(k)


# ---------------------------------------------------------------- modèle principal
class MoteurSBERT(MoteurBase):
    """Embeddings SBERT. Les embeddings du référentiel sont calculés une seule fois
    et mis en cache dans des fichiers .npy (voir build_embeddings.py)."""
    nom = "SBERT"

    def __init__(self, competences: pd.DataFrame, metiers: pd.DataFrame | None = None,
                 modele: str = MODELE_DEFAUT, dossier_embeddings: str | Path | None = None,
                 avec_mots_cles: bool = True,
                 encodeur: Callable[[list[str]], np.ndarray] | None = None):
        super().__init__(competences, metiers, avec_mots_cles)
        self.modele_nom = modele
        self._encodeur_externe = encodeur  # injection pour les tests unitaires
        self._modele = None
        dossier = Path(dossier_embeddings) if dossier_embeddings else None
        self.emb_comp = self._charger_ou_calculer("competences", self.textes_comp, dossier)
        if self.metiers is not None:
            self.emb_met = self._charger_ou_calculer("metiers", self.textes_met, dossier)

    def _modele_st(self):
        if self._modele is None:
            from sentence_transformers import SentenceTransformer  # import différé : lourd
            # token=False : le modèle est public. Sans cela, un token Hugging Face
            # expiré enregistré sur la machine fait échouer le téléchargement du
            # tokenizer (erreur trompeuse « Unrecognized processing class »).
            self._modele = SentenceTransformer(self.modele_nom, token=False)
        return self._modele

    def encoder(self, textes: list[str]) -> np.ndarray:
        if self._encodeur_externe is not None:
            return _normaliser(self._encodeur_externe(textes))
        vecteurs = self._modele_st().encode(textes, batch_size=64, convert_to_numpy=True,
                                            normalize_embeddings=True,
                                            show_progress_bar=False)
        return _normaliser(vecteurs)

    def _suffixe(self) -> str:
        return "avec_mots_cles" if self.avec_mots_cles else "sans_mots_cles"

    def _charger_ou_calculer(self, nom: str, textes: list[str],
                             dossier: Path | None) -> np.ndarray:
        empreinte = _empreinte(textes, self.modele_nom)
        if dossier is not None:
            f_npy = dossier / f"{nom}_sbert_{self._suffixe()}.npy"
            f_meta = dossier / f"{nom}_sbert_{self._suffixe()}.json"
            if f_npy.exists() and f_meta.exists():
                meta = json.loads(f_meta.read_text(encoding="utf-8"))
                if meta.get("empreinte") == empreinte:
                    return np.load(f_npy)
                warnings.warn(f"Cache {f_npy.name} obsolète (référentiel ou modèle modifié) : "
                              "recalcul des embeddings.")
        emb = self.encoder(textes)
        if dossier is not None:
            self.sauvegarder(nom, emb, empreinte, dossier)
        return emb

    def sauvegarder(self, nom: str, emb: np.ndarray, empreinte: str, dossier: Path) -> None:
        dossier.mkdir(parents=True, exist_ok=True)
        ids = (self.competences["CompetencyID"] if nom == "competences"
               else self.metiers["JobID"]).tolist()
        np.save(dossier / f"{nom}_sbert_{self._suffixe()}.npy", emb)
        meta = {"modele": self.modele_nom, "empreinte": empreinte, "dimension": int(emb.shape[1]),
                "avec_mots_cles": self.avec_mots_cles, "ids_dans_l_ordre": ids}
        (dossier / f"{nom}_sbert_{self._suffixe()}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- baseline
class MoteurTFIDF(MoteurBase):
    """Baseline lexicale : sac de mots pondéré TF-IDF (unigrammes + bigrammes).
    Elle ne reconnaît une compétence que si l'utilisateur emploie les mêmes mots
    (même forme exacte : "dashboards" ≠ "dashboard")."""
    nom = "TF-IDF"

    def __init__(self, competences: pd.DataFrame, metiers: pd.DataFrame | None = None,
                 avec_mots_cles: bool = True, ngram_range: tuple[int, int] = (1, 2)):
        super().__init__(competences, metiers, avec_mots_cles)
        self.vectoriseur = TfidfVectorizer(stop_words=STOPWORDS_FR, ngram_range=ngram_range,
                                           sublinear_tf=True,
                                           token_pattern=r"(?u)\b\w[\w+#]+")
        # Vocabulaire appris sur tout le référentiel (compétences + métiers).
        self.vectoriseur.fit(self.textes_comp + self.textes_met)
        self.emb_comp = self.encoder(self.textes_comp)
        if self.metiers is not None:
            self.emb_met = self.encoder(self.textes_met)

    def encoder(self, textes: list[str]):
        return self.vectoriseur.transform(textes)  # déjà normalisé L2 par scikit-learn
