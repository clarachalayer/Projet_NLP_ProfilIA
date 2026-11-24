"""Import d'un profil LinkedIn pour pré-remplir le questionnaire ProfilIA.

Deux sources possibles :
  - le PDF exporté depuis LinkedIn (« Plus » -> « Enregistrer au format PDF »), lu avec pypdf ;
  - le texte du profil copié-collé (aucune dépendance).

Le texte est découpé selon les titres de section de LinkedIn (en français ou en anglais),
puis transformé en valeurs pour le formulaire : formation, situation, années d'expérience,
textes libres et domaines probables.
"""
from __future__ import annotations

import re
from collections import Counter

# Titre de section LinkedIn -> nom interne
SECTIONS = {
    "coordonnées": "contact", "contact": "contact",
    "principales compétences": "competences", "top skills": "competences",
    "compétences": "competences", "skills": "competences",
    "languages": "langues", "langues": "langues",
    "certifications": "certifications", "honors-awards": "distinctions", "distinctions": "distinctions",
    "publications": "publications", "projets": "projets", "projects": "projets",
    "résumé": "resume", "summary": "resume", "infos": "resume", "about": "resume",
    "expérience": "experience", "experience": "experience",
    "formation": "formation", "education": "formation",
    "bénévolat": "benevolat", "volunteer experience": "benevolat",
}

MOTS_STAGE = re.compile(r"\b(alternan\w*|apprenti\w*|stagiaire|stage|intern(ship)?|work[- ]study)\b", re.I)
PIED_DE_PAGE = re.compile(r"^page \d+ (sur|of) \d+$", re.I)
LIGNE_DATE = re.compile(
    r"^(janv|févr|mars|avr|mai|juin|juil|août|sept|oct|nov|déc|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"\w*\.?\s+\d{4}|^\d{4}\s*[-–]", re.I)
DUREE = re.compile(r"\((?:(\d+)\s*(?:ans?|years?|yrs?))?\s*(?:(\d+)\s*(?:mois|months?|mos?))?\)", re.I)


def lire_pdf(fichier) -> str:
    """Texte brut d'un PDF LinkedIn. Lève ImportError si pypdf n'est pas installé."""
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(fichier).pages)


def decouper_sections(texte: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {"entete": []}
    courante = "entete"
    for brute in texte.splitlines():
        ligne = brute.strip()
        if not ligne or PIED_DE_PAGE.match(ligne):
            continue
        cle = SECTIONS.get(ligne.lower())
        if cle:
            courante = cle
            sections.setdefault(cle, [])
        else:
            sections.setdefault(courante, []).append(ligne)
    return sections


def mois_experience(lignes: list[str]) -> int:
    total = 0
    for ligne in lignes:
        for ans, mois in DUREE.findall(ligne):
            total += int(ans or 0) * 12 + int(mois or 0)
    return total


def tranche_experience(mois: int) -> str:
    if mois == 0:
        return "Aucune"
    if mois < 12:
        return "< 1 an"
    if mois < 36:
        return "1 à 3 ans"
    return "3 à 5 ans" if mois < 60 else "> 5 ans"


def texte_lisible(lignes: list[str], max_mots: int = 300) -> str:
    """Retire dates et durées, puis recolle les lignes en phrases pour SBERT."""
    utiles = [l for l in lignes if not LIGNE_DATE.match(l) and not DUREE.fullmatch(l)]
    texte = ". ".join(l.rstrip(".") for l in utiles)
    mots = texte.split()
    return " ".join(mots[:max_mots])


def domaines_probables(texte: str, mots_cles: dict[str, list[str]], max_domaines: int = 2) -> list[str]:
    """Domaines dont les mots-clés du référentiel apparaissent le plus dans le profil."""
    bas = texte.lower()
    score = Counter({d: sum(1 for m in mots if re.search(rf"\b{re.escape(m)}\b", bas))
                     for d, mots in mots_cles.items()})
    if not score or score.most_common(1)[0][1] < 2:
        return []
    meilleur = score.most_common(1)[0][1]
    return [d for d, s in score.most_common(max_domaines) if s >= max(2, meilleur / 2)]


def analyser_profil(texte: str, mots_cles: dict[str, list[str]]) -> dict:
    """Valeurs à pré-remplir, sous forme {champ du formulaire: valeur}. Les champs absents sont omis."""
    s = decouper_sections(texte)
    experience, formation = s.get("experience", []), s.get("formation", [])
    profil: dict = {}

    if formation:
        profil["formation"] = " · ".join(formation[:2])[:80]
    if experience:
        profil["experience"] = texte_lisible(experience)
        profil["xp"] = tranche_experience(mois_experience(experience))
        # poste actuel en alternance / stage, ou formation en cours -> étudiant·e
        en_cours = any(re.search(r"(present|aujourd'hui|présent)", l, re.I) for l in formation)
        actuel = " ".join(experience[:4])
        profil["situation"] = "Étudiant·e" if MOTS_STAGE.search(actuel) or en_cours else "En poste"
    resume = s.get("resume", []) + s.get("projets", [])
    if resume:
        profil["projet"] = texte_lisible(resume, max_mots=200)
    competences = s.get("competences", []) + s.get("certifications", [])
    if competences:
        profil["competences_linkedin"] = ", ".join(competences)

    domaines = domaines_probables(" ".join(sum(s.values(), [])), mots_cles)
    if domaines:
        profil["domaines"] = domaines
    return profil
