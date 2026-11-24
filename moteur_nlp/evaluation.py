"""
Comparaison SBERT vs TF-IDF sur un jeu de phrases annotées (jeu_test_phrases.csv).

Usage :
    python evaluation.py              # SBERT + TF-IDF, avec et sans mots-clés
    python evaluation.py --sans-sbert # baseline seule (si le modèle n'est pas disponible)
    python evaluation.py --demo "j'ai fait des dashboards"

Métriques (classement des 122 compétences pour chaque phrase) :
- hit@1 : la bonne compétence est classée 1re ;
- hit@3 : elle est dans le top 3 ;
- MRR   : moyenne de 1/rang (1 = parfait, 0,5 = toujours 2e...). Plus nuancé que hit@k.
Si une phrase a plusieurs compétences attendues, on retient la mieux classée.

Les phrases sont séparées en deux groupes, calculés automatiquement :
- "recouvrement"  : la phrase partage au moins un mot utile avec la compétence attendue ;
- "paraphrase"    : aucun mot en commun -> TF-IDF est structurellement aveugle,
                    c'est là que SBERT doit faire la différence.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from moteur import (chemin_donnees, MoteurSBERT, MoteurTFIDF, charger_competences, charger_metiers,
                    textes_competences)
from pretraitement import nettoyer

ICI = Path(__file__).resolve().parent
PHRASES_DEMO = [
    "J'ai fait des dashboards pour suivre les ventes.",
    "Je m'occupe des plus gros clients de la boîte.",
    "J'emballe mes applis dans des conteneurs pour qu'elles tournent partout.",
]


def construire_moteurs(comp, met, avec_sbert: bool, dossier_emb: Path) -> list:
    moteurs = []
    for avec in (True, False):
        moteurs.append((f"TF-IDF | mots-clés={'oui' if avec else 'non'}",
                        MoteurTFIDF(comp, met, avec_mots_cles=avec)))
        if avec_sbert:
            moteurs.append((f"SBERT | mots-clés={'oui' if avec else 'non'}",
                            MoteurSBERT(comp, met, dossier_embeddings=dossier_emb,
                                        avec_mots_cles=avec)))
    return moteurs


def type_de_phrase(phrase: str, attendues: list[str], comp: pd.DataFrame,
                   analyseur) -> str:
    textes = dict(zip(comp["CompetencyID"], textes_competences(comp, avec_mots_cles=True)))
    mots_phrase = set(analyseur(nettoyer(phrase)))
    mots_ref = set().union(*(analyseur(textes[c]) for c in attendues))
    return "recouvrement" if mots_phrase & mots_ref else "paraphrase"


def evaluer(nom: str, moteur, jeu: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for _, r in jeu.iterrows():
        res = moteur.scores_competences(r["phrase"])
        classement = res["CompetencyID"].tolist()
        rang = min(classement.index(c) + 1 for c in r["attendues"])
        lignes.append({
            "moteur": nom, "phrase": r["phrase"], "type": r["type"],
            "attendues": "|".join(r["attendues"]), "rang": rang,
            "top1": classement[0], "score_top1": round(float(res["score"].iloc[0]), 3),
            "hit@1": rang == 1, "hit@3": rang <= 3, "rr": 1 / rang,
        })
    return pd.DataFrame(lignes)


def resumer(detail: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        return pd.Series({"n": len(g), "hit@1": g["hit@1"].mean(), "hit@3": g["hit@3"].mean(),
                          "MRR": g["rr"].mean(), "rang_median": g["rang"].median()})
    tout = detail.groupby("moteur").apply(agg, include_groups=False).assign(type="toutes")
    par_type = detail.groupby(["moteur", "type"]).apply(agg, include_groups=False).reset_index("type")
    return (pd.concat([tout, par_type]).reset_index()
            .sort_values(["type", "MRR"], ascending=[True, False]).round(3).astype({"n": int}))


def demo(moteurs: list, phrases: list[str], k: int = 3) -> None:
    for phrase in phrases:
        print(f"\n« {phrase} »")
        for nom, m in moteurs:
            if "non" in nom:
                continue
            print(f"  {nom.split(' |')[0]}")
            for r in m.top_competences(phrase, k).itertuples():
                print(f"    {r.CompetencyID:<5} {r.score:5.2f}  {r.Competency[:70]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--competences", default=None)
    p.add_argument("--metiers", default=None)
    p.add_argument("--jeu", default=ICI / "jeu_test_phrases.csv")
    p.add_argument("--embeddings", default=ICI / "embeddings")
    p.add_argument("--sortie", default=ICI / "resultats")
    p.add_argument("--sans-sbert", action="store_true")
    p.add_argument("--demo", nargs="*", help="phrases à tester (défaut : phrases de démo)")
    a = p.parse_args()

    comp = charger_competences(a.competences or chemin_donnees("competences.csv"))
    met = charger_metiers(a.metiers or chemin_donnees("metiers.csv"))
    avec_sbert = not a.sans_sbert
    if avec_sbert:
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            warnings.warn("sentence-transformers absent : évaluation TF-IDF seule.")
            avec_sbert = False
    moteurs = construire_moteurs(comp, met, avec_sbert, Path(a.embeddings))

    jeu = pd.read_csv(a.jeu, sep=";", encoding="utf-8")
    jeu["attendues"] = jeu["competences_attendues"].str.split("|")
    inconnues = set(sum(jeu["attendues"], [])) - set(comp["CompetencyID"])
    if inconnues:
        raise ValueError(f"IDs attendus absents du référentiel : {inconnues}")
    analyseur = MoteurTFIDF(comp).vectoriseur.build_analyzer()
    jeu["type"] = [type_de_phrase(ph, att, comp, analyseur)
                   for ph, att in zip(jeu["phrase"], jeu["attendues"])]

    detail = pd.concat([evaluer(nom, m, jeu) for nom, m in moteurs], ignore_index=True)
    resume = resumer(detail)
    sortie = Path(a.sortie)
    sortie.mkdir(exist_ok=True)
    detail.to_csv(sortie / "evaluation_detail.csv", sep=";", index=False, encoding="utf-8")
    resume.to_csv(sortie / "evaluation_resume.csv", sep=";", index=False, encoding="utf-8")

    print(f"Jeu de test : {len(jeu)} phrases "
          f"({(jeu['type'] == 'paraphrase').sum()} paraphrases sans mot commun)\n")
    print(resume.to_string(index=False))
    demo(moteurs, a.demo if a.demo else PHRASES_DEMO)
    print(f"\nDétail par phrase : {sortie / 'evaluation_detail.csv'}")


if __name__ == "__main__":
    main()
