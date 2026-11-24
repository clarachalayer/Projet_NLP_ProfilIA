"""
Calcule une seule fois les embeddings SBERT du référentiel et les enregistre en .npy.

Usage (depuis le dossier moteur_nlp) :
    python build_embeddings.py
    python build_embeddings.py --competences data/competences.csv --metiers data/metiers.csv

À relancer chaque fois que la personne A modifie competences.csv ou metiers.csv.
(Le moteur détecte de toute façon un cache obsolète et le recalcule, avec un avertissement.)

Fichiers produits dans embeddings/ :
    competences_sbert_avec_mots_cles.npy / .json   (version utilisée par défaut)
    competences_sbert_sans_mots_cles.npy / .json   (pour l'ablation de l'évaluation)
    metiers_sbert_*.npy / .json
Le .json garde le modèle, la dimension et l'ordre des IDs : la ligne i du .npy
correspond à ids_dans_l_ordre[i].
"""
import argparse
import time
from pathlib import Path

from moteur import MODELE_DEFAUT, chemin_donnees, MoteurSBERT, charger_competences, charger_metiers

ICI = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--competences", default=None)
    p.add_argument("--metiers", default=None)
    p.add_argument("--sortie", default=ICI / "embeddings")
    p.add_argument("--modele", default=MODELE_DEFAUT)
    a = p.parse_args()

    comp = charger_competences(a.competences or chemin_donnees("competences.csv"))
    met = charger_metiers(a.metiers or chemin_donnees("metiers.csv"))
    print(f"Référentiel : {len(comp)} compétences, {len(met)} métiers. Modèle : {a.modele}")
    for avec in (True, False):
        t0 = time.time()
        m = MoteurSBERT(comp, met, modele=a.modele, dossier_embeddings=a.sortie, avec_mots_cles=avec)
        print(f"  mots-clés={'oui' if avec else 'non'} -> compétences {m.emb_comp.shape}, "
              f"métiers {m.emb_met.shape} ({time.time() - t0:.1f} s)")
    print(f"Embeddings enregistrés dans {Path(a.sortie).resolve()}")


if __name__ == "__main__":
    main()
