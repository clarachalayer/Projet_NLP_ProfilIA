"""Scoring (partie C) : réponses du formulaire -> compétences -> classement des métiers.

1. score_ferme  : questions Oui/Non, échelles de Likert, outils cochés
2. score_ouvert : textes libres comparés aux compétences par SBERT
3. score        : fusion des deux par compétence
4. métiers      : couverture pondérée lissée + intérêt déclaré + affinité avec le poste visé
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from moteur_nlp.moteur import MoteurBase
from moteur_nlp.pretraitement import decouper_en_phrases

POIDS_FERME, POIDS_OUVERT = 0.4, 0.6
POIDS_COUVERTURE, POIDS_INTERET, POIDS_AFFINITE = 0.75, 0.15, 0.10
LISSAGE_K = 2.0
# Similarités en écarts-types par phrase : reste valable si le modèle SBERT change.
Z_MIN, Z_MAX = 1.5, 3.5
# Seule valeur absolue, propre à MiniLM : sous ce cosinus, la phrase ne parle d'aucune compétence.
COSINUS_MIN = 0.39
SCORE_OUI, SCORE_OUTIL = 0.6, 0.5
SEUIL_ACQUIS = POIDS_FERME * SCORE_OUI  # un « Oui » suffit, même sans preuve dans le texte

_NEGATION = re.compile(
    r"\bjamais\b|\baucune?\b|\bn(?:e\s|').*\b(?:pas|plus|rien)\b|\bpas (?:de|du|d'|envie)\b|\bdéteste"
    r"|\b(?:préfère|préférerais|veux|voudrais|souhaite|aimerais) éviter\b", re.I)


def phrases_affirmatives(textes: list[str]) -> list[str]:
    """SBERT ignore presque la négation : on écarte les propositions négatives."""
    propositions = []
    for t in textes:
        for phrase in decouper_en_phrases(t or ""):
            propositions += re.split(r",?\s+\bmais\b\s+", phrase)
    return [p for p in propositions if len(p) >= 2 and not _NEGATION.search(p)]


def scores_ouverts(moteur: MoteurBase, textes: list[str]) -> pd.DataFrame:
    df = pd.DataFrame({"score_ouvert": 0.0, "preuve": ""}, index=moteur.competences["CompetencyID"])
    phrases = phrases_affirmatives(textes)
    if not phrases:
        return df
    s = moteur.similarites(phrases)
    z = (s - s.mean(axis=1, keepdims=True)) / np.maximum(s.std(axis=1, keepdims=True), 1e-9)
    force = np.clip((z - Z_MIN) / (Z_MAX - Z_MIN), 0, 1)
    force[s.max(axis=1) < COSINUS_MIN] = 0
    df["score_ouvert"] = force.max(axis=0)
    df["preuve"] = [phrases[i] if force[i, j] > 0 else "" for j, i in enumerate(force.argmax(axis=0))]
    return df


def _cite(outil: str, texte: str) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(v.strip())}(?!\w)", texte, re.I)
               for v in outil.split("/") if len(v.strip()) >= 2)


def scores_fermes(competences: pd.DataFrame, reponse: dict) -> pd.Series:
    """Score déclaré par compétence ; NaN si le formulaire n'a rien demandé dessus."""
    outils = list(reponse.get("outils") or []) + re.split(r"[,;]", reponse.get("autres_outils") or "")
    scores = {}
    for c in competences.itertuples():
        niveau = (reponse.get("likert") or {}).get(c.BlockName)
        score = (niveau - 1) / 4 if niveau else np.nan
        texte = f"{c.Competency} {getattr(c, 'Keywords', '')}"
        if any(_cite(o, texte) for o in outils if o.strip()):
            score = np.nanmax([score, SCORE_OUTIL])
        oui_non = (reponse.get("guidees") or {}).get(c.CompetencyID, {}).get("reponse")
        if oui_non == "Oui":
            score = np.nanmax([score, SCORE_OUI])
        elif oui_non == "Non":
            score = 0.0
        scores[c.CompetencyID] = score
    return pd.Series(scores, dtype=float)


def textes_competences_reponse(reponse: dict) -> list[str]:
    """Textes libres qui décrivent des compétences (expérience, réalisation, détails des « Oui »).
    poste_vise exprime une envie, pas une compétence : il sert seulement à l'affinité métier."""
    textes = [reponse.get("experience", ""), reponse.get("projet", "")]
    textes += [g["detail"] for g in (reponse.get("guidees") or {}).values() if g["reponse"] == "Oui"]
    return textes


def scorer_competences(moteur: MoteurBase, reponse: dict) -> pd.DataFrame:
    df = moteur.competences.set_index("CompetencyID")[["Competency", "BlockName"]].copy()
    df["score_ferme"] = scores_fermes(moteur.competences, reponse)
    df = df.join(scores_ouverts(moteur, textes_competences_reponse(reponse)))
    df["score"] = POIDS_FERME * df["score_ferme"].fillna(0) + POIDS_OUVERT * df["score_ouvert"]
    return df


def scores_blocs(comp: pd.DataFrame) -> pd.DataFrame:
    """Profil par bloc : Sᵢ = moyenne des scores des compétences du bloc i (tous les métiers confondus)."""
    g = comp.assign(score_ferme=comp["score_ferme"].fillna(0),
                    acquise=comp["score"] >= SEUIL_ACQUIS).groupby("BlockName", sort=False)
    return pd.DataFrame({"score": g["score"].mean(), "score_ferme": g["score_ferme"].mean(),
                         "score_ouvert": g["score_ouvert"].mean(), "nb_acquises": g["acquise"].sum(),
                         "nb_competences": g.size()}).sort_values("score", ascending=False)


def couverture_par_bloc(comp: pd.DataFrame, requis: dict[str, int]) -> tuple[pd.DataFrame, float]:
    """Couverture d'un métier, bloc par bloc (formule du sujet) :
        Sᵢ = moyenne pondérée des scores des compétences requises du bloc i
        Wᵢ = somme des poids (1 = utile, 2 = clé) de ces compétences
        couverture = Σ Wᵢ·Sᵢ / Σ Wᵢ
    Un bloc où le métier exige beaucoup de compétences clés pèse donc plus lourd."""
    poids = pd.Series(requis, dtype=float)
    df = comp.loc[poids.index, ["BlockName", "score"]].assign(poids=poids)
    df["pondere"] = df["poids"] * df["score"]
    blocs = df.groupby("BlockName", sort=False).agg(W=("poids", "sum"), somme=("pondere", "sum"))
    blocs["S"] = blocs["somme"] / blocs["W"]
    blocs = blocs[["S", "W"]].sort_values("W", ascending=False)
    return blocs, float((blocs["W"] * blocs["S"]).sum() / blocs["W"].sum())


def affinite_metiers(moteur: MoteurBase, texte: str) -> pd.Series:
    ids = moteur.metiers["JobID"]
    phrases = phrases_affirmatives([texte])
    if not phrases:
        return pd.Series(0.0, index=ids)
    s = moteur.similarites(phrases, cible="metiers").max(axis=0)
    z = (s - s.mean()) / max(s.std(), 1e-9)
    return pd.Series(np.clip(z / 3, 0, 1), index=ids)


def scorer_metiers(moteur: MoteurBase, reponse: dict, metiers_cibles: list[str] = (),
                   competences: pd.DataFrame | None = None) -> pd.DataFrame:
    """Classement des métiers. metiers_cibles : métiers des domaines choisis (intérêt partiel)."""
    comp = scorer_competences(moteur, reponse) if competences is None else competences
    affinite = affinite_metiers(moteur, reponse.get("poste_vise", ""))
    choisis = reponse.get("metiers_attirants") or []
    lignes = []
    for m in moteur.metiers.itertuples():
        requis = {c: int(p) for c, p in (x.split(":") for x in m.RequiredCompetencies.split("|"))}
        poids = pd.Series(requis, dtype=float)
        s = comp.loc[poids.index]

        def moyenne(colonne):
            return float((poids * s[colonne].fillna(0)).sum() / (poids.sum() + LISSAGE_K))

        interet = 1.0 if m.JobTitle in choisis else 0.5 if m.JobTitle in metiers_cibles else 0.0
        # couverture = Σ WᵢSᵢ / (Σ Wᵢ + K) : le lissage K évite qu'un métier à 3 compétences
        # dépasse un métier à 15 compétences sur une seule bonne réponse.
        couverture = moyenne("score")
        blocs, _ = couverture_par_bloc(comp, requis)
        ordre = poids.sort_values(ascending=False, kind="stable").index
        lignes.append({
            "JobID": m.JobID, "JobTitle": m.JobTitle, "Description": m.Description,
            "score": POIDS_COUVERTURE * couverture + POIDS_INTERET * interet
                     + POIDS_AFFINITE * affinite[m.JobID],
            "couverture": couverture, "score_ferme": moyenne("score_ferme"),
            "score_ouvert": moyenne("score_ouvert"), "interet": interet, "affinite": affinite[m.JobID],
            "acquises": [c for c in s["score"].sort_values(ascending=False, kind="stable").index
                         if s.at[c, "score"] >= SEUIL_ACQUIS],
            "manquantes": [c for c in ordre if s.at[c, "score"] < SEUIL_ACQUIS],
            "blocs": blocs,  # Sᵢ et Wᵢ par bloc, pour le graphique et l'explication
        })
    return pd.DataFrame(lignes).sort_values("score", ascending=False, ignore_index=True)
