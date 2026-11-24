"""Explications rédigées à partir des résultats du scoring (règles + modèles de phrases).

Aucune IA générative : chaque phrase est construite à partir des scores calculés
(couverture par bloc, preuves SBERT, intérêt déclaré, affinité avec le poste visé),
ce qui rend l'explication transparente et toujours cohérente avec le classement.
"""
from __future__ import annotations

import pandas as pd

from scoring.scoring import SEUIL_ACQUIS


def niveau(s: float) -> str:
    """Traduction d'un score [0, 1] en mot, pour des phrases lisibles."""
    return "forte" if s >= 0.6 else "solide" if s >= 0.4 else "partielle" if s >= 0.2 else "faible"


def _liste(mots: list[str]) -> str:
    return mots[0] if len(mots) == 1 else ", ".join(mots[:-1]) + " et " + mots[-1]


def synthese_profil(blocs: pd.DataFrame, comp: pd.DataFrame, blocs_cibles: list[str]) -> list[str]:
    """Quelques phrases qui résument le profil. blocs_cibles : blocs utiles aux métiers visés."""
    phrases = []
    forts = blocs[blocs["score"] >= 0.2].head(3)
    if len(forts):
        phrases.append("**Vos points forts** : " + _liste(
            [f"{b} ({r.score:.0%})" for b, r in forts.iterrows()]) + ".")
    # Tri sur le score combiné : score_ouvert sature vite à 1, le croiser avec les réponses
    # fermées fait remonter les compétences confirmées par les deux sources.
    prouvees = comp[comp["score_ouvert"] > 0].sort_values(["score", "score_ouvert"], ascending=False).head(3)
    if len(prouvees):
        phrases.append("**Compétences les mieux démontrées par vos textes** (similarité sémantique) : "
                       + _liste([f"« {c.lower()} »" for c in prouvees["Competency"]]) + ".")
    else:
        phrases.append("Vos textes libres n'ont fait ressortir aucune compétence avec certitude : "
                       "détailler davantage vos missions améliorerait l'analyse.")
    faibles = [b for b in blocs_cibles if b in blocs.index and blocs.at[b, "score"] < 0.2]
    if faibles:
        phrases.append("**À renforcer pour les métiers qui vous attirent** : " + _liste(faibles[:3]) + ".")
    return phrases


def expliquer_metier(m, comp: pd.DataFrame, rang: int) -> str:
    """Explication d'une recommandation (m : ligne de scorer_metiers)."""
    blocs = m.blocs
    principaux = blocs.head(3)  # blocs les plus exigés par le métier (Wᵢ les plus grands)
    fort = principaux["S"].idxmax()
    morceaux = [
        f"Ce métier arrive **{rang}{'er' if rang == 1 else 'e'}** avec un score de **{m.score:.0%}**. "
        f"Vos réponses couvrent **{m.couverture:.0%}** de ses compétences requises "
        f"(pondérées), avec une couverture {niveau(principaux.at[fort, 'S'])} "
        f"en *{fort}* ({principaux.at[fort, 'S']:.0%})."
    ]
    # Preuve sémantique : la phrase de l'utilisateur la plus proche d'une compétence clé du métier.
    avec_preuve = [c for c in m.acquises if comp.at[c, "preuve"]]
    if avec_preuve:
        c = max(avec_preuve, key=lambda x: (comp.at[x, "score"], comp.at[x, "score_ouvert"]))
        morceaux.append(f"Votre phrase « {comp.at[c, 'preuve']} » a été rapprochée sémantiquement "
                        f"de la compétence « {comp.at[c, 'Competency'].lower()} ».")
    if m.interet == 1.0:
        morceaux.append("Vous l'avez sélectionné parmi les métiers qui vous attirent.")
    elif m.interet == 0.5:
        morceaux.append("Il fait partie des domaines que vous avez choisis.")
    if m.affinite >= 0.3:
        morceaux.append("Ce que vous décrivez de votre poste idéal est proche de sa description.")
    faibles = principaux[principaux["S"] < SEUIL_ACQUIS].index.tolist()
    if faibles:
        morceaux.append(f"Pour progresser : *{_liste(faibles)}*.")
    return " ".join(morceaux)
