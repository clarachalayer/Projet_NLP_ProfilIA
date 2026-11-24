
import json
import os
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
COMPETENCES_CSV = os.path.join(DATA_DIR, "competences.csv")
METIERS_CSV = os.path.join(DATA_DIR, "metiers.csv")
REPONSES_CSV = os.path.join(DATA_DIR, "reponses.csv")
REPONSES_JSON = os.path.join(DATA_DIR, "reponses.json")

# Volume de texte libre : en dessous du minimum, SBERT n'a pas assez de matière
MOTS_MIN, MOTS_CIBLE = 60, 150

NIVEAUX = {1: "Débutant", 2: "Notions", 3: "Intermédiaire", 4: "Avancé", 5: "Expert"}

OUTILS = [
    "Python", "SQL", "R", "Excel", "pandas / NumPy", "scikit-learn",
    "PyTorch / TensorFlow", "Hugging Face", "Spark", "Airflow / dbt",
    "Docker", "Kubernetes", "Cloud (AWS, GCP, Azure)", "MLflow", "Git / CI-CD",
    "Power BI / Tableau",
]

# Questions ouvertes : le cœur de l'analyse SBERT. Les conseils orientent
# l'utilisateur vers le vocabulaire des compétences du référentiel.
QUESTIONS_OUVERTES = [
    ("experience", "Vos expériences en data ou en IA",
     "Stages, alternance, emplois, cours : quelles missions avez-vous menées concrètement ?",
     "Ex. : En stage chez un assureur, j'ai nettoyé des données clients avec pandas, écrit des "
     "requêtes SQL et construit un tableau de bord Power BI pour suivre les résiliations."),
    ("projet", "Votre projet le plus marquant",
     "Le problème, les données, la méthode, les outils et le résultat obtenu.",
     "Ex. : J'ai entraîné un modèle CamemBERT pour classer des tickets clients (F1 de 0,87), "
     "puis je l'ai exposé dans une API FastAPI conteneurisée avec Docker."),
    ("poste_vise", "Le poste et les missions que vous visez",
     "Ce que vous voulez faire au quotidien, et ce que vous préférez éviter.",
     "Ex. : Je veux concevoir et améliorer des modèles de langage en équipe R&D ; "
     "je préfère éviter le reporting répétitif."),
]

# Questions guidées : une par famille de métiers du référentiel,
# avec une relance libre qui n'apparaît que si la réponse est « Oui ».
QUESTIONS_GUIDEES = [
    ("modelisation", "Avez-vous déjà entraîné et évalué un modèle de machine learning ?",
     "Quel modèle, pour prédire quoi, évalué avec quelles métriques ?"),
    ("texte_image", "Avez-vous déjà travaillé sur du texte ou des images (NLP, vision) ?",
     "Quel problème, quelles données, quels modèles ?"),
    ("pipeline", "Avez-vous déjà construit un pipeline ou un entrepôt de données ?",
     "Quelles sources, quels volumes, quels outils (ETL, Spark, Airflow…) ?"),
    ("production", "Avez-vous déjà mis un modèle ou un traitement en production ?",
     "Comment : API, conteneurs, cloud, CI/CD, monitoring… ?"),
    ("restitution", "Avez-vous déjà présenté des analyses à des équipes métier ?",
     "Sous quelle forme : tableau de bord, rapport, présentation… ?"),
    ("pilotage", "Avez-vous déjà piloté un projet ou coordonné une équipe ?",
     "Quel projet, combien de personnes, quel était votre rôle ?"),
]


# --------------------------------------------------------------------------
# Données et stockage
# --------------------------------------------------------------------------
@st.cache_data
def charger_referentiel():
    comp = pd.read_csv(COMPETENCES_CSV, sep=";", encoding="utf-8-sig")
    metiers = pd.read_csv(METIERS_CSV, sep=";", encoding="utf-8-sig")
    blocs = comp.drop_duplicates("BlockID").sort_values("BlockID")["BlockName"].tolist()
    return blocs, metiers["JobTitle"].tolist()


def sauvegarder(reponse: dict):
    """Ajoute la réponse au CSV (une ligne par personne) et au JSON (liste)."""
    os.makedirs(DATA_DIR, exist_ok=True)

    ligne = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
             for k, v in reponse.items()}
    pd.DataFrame([ligne]).to_csv(
        REPONSES_CSV, mode="a", index=False,
        header=not os.path.exists(REPONSES_CSV), encoding="utf-8",
    )

    toutes = []
    if os.path.exists(REPONSES_JSON):
        with open(REPONSES_JSON, encoding="utf-8") as f:
            toutes = json.load(f)
    toutes.append(reponse)
    with open(REPONSES_JSON, "w", encoding="utf-8") as f:
        json.dump(toutes, f, ensure_ascii=False, indent=2)


def nb_mots(*textes: str) -> int:
    return sum(len(t.split()) for t in textes if t)


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------
CSS = """
<style>
#MainMenu, footer, [data-testid="stDecoration"] { display: none; }
.block-container { max-width: 780px; padding-top: 2rem; padding-bottom: 4rem; }

.pia-hero {
  background: linear-gradient(135deg, #4F46E5 0%, #6D5BF5 55%, #06B6D4 100%);
  border-radius: 20px; padding: 2.2rem 2rem; color: #fff; margin-bottom: 1.5rem;
  box-shadow: 0 12px 30px rgba(79, 70, 229, .25);
}
.pia-logo { font-size: 1rem; font-weight: 700; letter-spacing: .02em; opacity: .95; }
.pia-logo span { background: #fff; color: #4F46E5; border-radius: 6px; padding: 0 .35rem; margin-left: .1rem; }
.pia-hero h1 { color: #fff; font-size: 1.9rem; line-height: 1.2; margin: .8rem 0 .5rem; padding: 0; }
.pia-hero p { margin: 0; opacity: .92; font-size: 1rem; }
.pia-steps { display: flex; gap: .5rem; flex-wrap: wrap; margin-top: 1.2rem; }
.pia-steps div { background: rgba(255,255,255,.16); border-radius: 999px; padding: .25rem .8rem; font-size: .82rem; }

.pia-section { display: flex; align-items: center; gap: .7rem; margin: .2rem 0 .3rem; }
.pia-num {
  flex: none; width: 2rem; height: 2rem; border-radius: 10px; background: #EEF0FF; color: #4F46E5;
  font-weight: 700; display: flex; align-items: center; justify-content: center;
}
.pia-section h3 { margin: 0; padding: 0; font-size: 1.2rem; }
.pia-sub { color: #5B5876; font-size: .92rem; margin: 0 0 .8rem 2.7rem; }

[data-testid="stVerticalBlockBorderWrapper"] {
  background: #fff; border-radius: 16px !important; border-color: #E6E8F2 !important;
  box-shadow: 0 2px 10px rgba(30, 27, 58, .04);
}
.pia-q { font-weight: 600; margin: .6rem 0 .1rem; }
.pia-hint { color: #6B6888; font-size: .85rem; margin-bottom: .35rem; }
.pia-footer { text-align: center; color: #8A87A3; font-size: .8rem; margin-top: 2rem; }
.pia-merci { text-align: center; padding: 2rem 1rem; }
.pia-merci h2 { color: #4F46E5; }
</style>
"""


def section(numero: int, titre: str, sous_titre: str):
    st.markdown(
        f'<div class="pia-section"><div class="pia-num">{numero}</div><h3>{titre}</h3></div>'
        f'<p class="pia-sub">{sous_titre}</p>',
        unsafe_allow_html=True,
    )


def libelle(titre: str, conseil: str = ""):
    html = f'<div class="pia-q">{titre}</div>'
    if conseil:
        html += f'<div class="pia-hint">{conseil}</div>'
    st.markdown(html, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="ProfilIA · Questionnaire", page_icon="🧭", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="pia-hero">
      <div class="pia-logo">Profil<span>IA</span></div>
      <h1>Quel métier de la data et de l'IA vous correspond ?</h1>
      <p>Racontez votre parcours avec vos propres mots : ProfilIA analyse vos réponses
         pour vous orienter vers les métiers qui vous ressemblent.</p>
      <div class="pia-steps"><div>⏱ 10 minutes</div><div>5 étapes</div><div>🔒 Réponses anonymisables</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

blocs, metiers = charger_referentiel()

# --- Écran de remerciement après envoi ---------------------------------------
if st.session_state.get("soumis"):
    with st.container(border=True):
        st.markdown(
            '<div class="pia-merci"><h2>Merci, vos réponses sont enregistrées ✅</h2>'
            f'<p>Référence de votre questionnaire : <b>{st.session_state["soumis"]}</b></p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Remplir un nouveau questionnaire", use_container_width=True):
            st.session_state.clear()
            st.rerun()
    st.stop()

# --- 1. Profil -----------------------------------------------------------------
with st.container(border=True):
    section(1, "Votre profil", "Quelques informations pour situer votre parcours.")
    c1, c2 = st.columns(2)
    nom = c1.text_input("Prénom ou pseudo", placeholder="Facultatif")
    formation = c2.text_input("Formation", placeholder="Ex. : Master 2 NLP")
    situation = st.segmented_control(
        "Vous êtes actuellement", ["Étudiant·e", "En poste", "En recherche", "En reconversion"],
        default="Étudiant·e",
    )
    experience_annees = st.segmented_control(
        "Expérience en data / IA (stages et alternance compris)",
        ["Aucune", "< 1 an", "1 à 3 ans", "3 à 5 ans", "> 5 ans"], default="Aucune",
    )
    metiers_attirants = st.pills(
        "Des métiers vous attirent déjà ? (facultatif)", metiers, selection_mode="multi",
    )

# --- 2. Parcours (texte libre) -----------------------------------------------------
textes = {}
with st.container(border=True):
    section(2, "Votre parcours, en quelques phrases",
            "C'est la partie la plus importante : soyez concret·e (tâches, méthodes, outils, résultats).")
    for cle, titre, conseil, exemple in QUESTIONS_OUVERTES:
        libelle(titre, conseil)
        textes[cle] = st.text_area(titre, placeholder=exemple, height=120,
                                   key=f"txt_{cle}", label_visibility="collapsed")

    total = nb_mots(*textes.values())
    st.progress(min(total / MOTS_CIBLE, 1.0),
                text=f"{total} mots · minimum {MOTS_MIN}, idéalement {MOTS_CIBLE} ou plus")

# --- 3. Questions guidées ----------------------------------------------------------
guidees = {}
with st.container(border=True):
    section(3, "Vos expériences en pratique",
            "Répondez Oui ou Non. Si oui, une phrase ou deux suffisent.")
    for cle, question, relance in QUESTIONS_GUIDEES:
        choix = st.segmented_control(question, ["Oui", "Non"], key=f"g_{cle}")
        detail = ""
        if choix == "Oui":
            detail = st.text_input(relance, key=f"gd_{cle}", placeholder=relance,
                                   label_visibility="collapsed")
        guidees[cle] = {"reponse": choix or "", "detail": detail}

# --- 4. Auto-évaluation (Likert) ---------------------------------------------------
with st.container(border=True):
    section(4, "Votre niveau par domaine", "Évaluez-vous honnêtement, de 1 (débutant) à 5 (expert).")
    likert = {}
    for bloc in blocs:
        likert[bloc] = st.select_slider(
            bloc, options=list(NIVEAUX), value=3, format_func=lambda n: f"{n} · {NIVEAUX[n]}",
            key=f"lk_{bloc}",
        )

# --- 5. Outils (cases à cocher) ----------------------------------------------------
with st.container(border=True):
    section(5, "Vos outils", "Cochez ceux que vous avez déjà utilisés sur un vrai projet.")
    colonnes = st.columns(4)
    outils = [o for i, o in enumerate(OUTILS)
              if colonnes[i % 4].checkbox(o, key=f"out_{o}")]
    autres_outils = st.text_input("Autres outils", placeholder="Ex. : FastAPI, Snowflake, LangChain…")

# --- Envoi ---------------------------------------------------------------------------
st.write("")
if st.button("Envoyer mes réponses", type="primary", use_container_width=True):
    erreurs = []
    if total < MOTS_MIN:
        erreurs.append(f"Développez un peu votre parcours (section 2) : {total}/{MOTS_MIN} mots.")
    manquantes = [q for (cle, q, _) in QUESTIONS_GUIDEES if not guidees[cle]["reponse"]]
    if manquantes:
        erreurs.append(f"Répondez aux {len(manquantes)} question(s) guidée(s) restante(s) (section 3).")

    if erreurs:
        for e in erreurs:
            st.error(e)
    else:
        reponse = {
            "id": uuid.uuid4().hex[:8],
            "date": datetime.now().isoformat(timespec="seconds"),
            "nom": nom,
            "formation": formation,
            "situation": situation,
            "experience_annees": experience_annees,
            "metiers_attirants": metiers_attirants,
            **textes,
            "guidees": guidees,
            "likert": likert,
            "outils": outils,
            "autres_outils": autres_outils,
        }
        sauvegarder(reponse)
        st.session_state["soumis"] = reponse["id"]
        st.rerun()

st.markdown('<div class="pia-footer">ProfilIA · Projet NLP M2</div>', unsafe_allow_html=True)
