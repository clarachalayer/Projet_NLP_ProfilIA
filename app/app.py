"""ProfilIA · formulaire adaptatif (partie D) : questionnaire pas à pas + stockage CSV/JSON.

Chaque étape s'adapte aux réponses précédentes :
  1. Profil      -> domaines puis métiers (issus de data/metiers.csv)
  2. Parcours    -> questions ouvertes reformulées selon la situation et les métiers choisis
  3. Expériences -> questions guidées générées à partir des compétences clés de ces métiers
  4. Niveaux     -> Likert sur les seuls blocs utiles, pré-réglé d'après l'étape 3
  5. Outils      -> outils des domaines choisis, pré-cochés d'après les textes libres
  6. Récap       -> relecture et envoi, puis scoring et affichage des métiers recommandés

Lancement depuis la racine du projet :  streamlit run app/app.py
"""
import html
import json
import os
import re
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)  # streamlit n'ajoute que app/ au chemin d'import

from moteur_nlp.moteur import MoteurSBERT, charger_competences, charger_metiers  # noqa: E402
from scoring.explications import expliquer_metier, synthese_profil  # noqa: E402
from scoring.scoring import (POIDS_AFFINITE, POIDS_COUVERTURE, POIDS_FERME, POIDS_INTERET,  # noqa: E402
                             POIDS_OUVERT, phrases_affirmatives, scorer_competences,
                             scorer_metiers, scores_blocs, textes_competences_reponse)
from import_profil import analyser_profil, lire_pdf  # noqa: E402  (app/import_profil.py)

DATA_DIR = os.path.join(BASE_DIR, "data")
COMPETENCES_CSV = os.path.join(DATA_DIR, "competences.csv")
METIERS_CSV = os.path.join(DATA_DIR, "metiers.csv")
REPONSES_CSV = os.path.join(DATA_DIR, "reponses.csv")
REPONSES_JSON = os.path.join(DATA_DIR, "reponses.json")

MOTS_MIN, MOTS_CIBLE = 60, 150  # texte libre : minimum pour SBERT, et cible idéale
NB_GUIDEES = 6                  # nombre de questions guidées posées
NB_LIKERT = 5                   # nombre maximum d'échelles de Likert
BLOCS_DATA = {1, 2, 3, 4, 5, 6}  # blocs regroupés dans le domaine « Data et IA »
BLOC_TRANSVERSE = 7
DOMAINE_DATA = "Data et IA"

NIVEAUX = {1: "Débutant", 2: "Notions", 3: "Intermédiaire", 4: "Avancé", 5: "Expert"}

# Outils proposés selon le domaine. Les variantes séparées par « / » servent
# aussi à détecter l'outil dans les textes libres pour le pré-cocher.
OUTILS_COMMUNS = ["Word / PowerPoint", "Excel", "Notion / Trello", "Teams / Slack"]
OUTILS_PAR_DOMAINE = {
    DOMAINE_DATA: ["Python", "SQL", "pandas / NumPy", "scikit-learn", "PyTorch / TensorFlow",
                   "Hugging Face", "Spark", "Airflow / dbt", "Docker", "MLflow", "Power BI / Looker"],
    "Commerce et vente": ["Salesforce", "HubSpot", "LinkedIn Sales Navigator", "Logiciel de caisse"],
    "Marketing": ["Google Analytics", "Google Ads", "Meta Ads", "HubSpot", "Brevo / Mailchimp", "SEMrush"],
    "Communication": ["Canva", "WordPress", "Hootsuite / Buffer", "Meltwater / Cision"],
    "Design et création": ["Figma", "Photoshop", "Illustrator", "InDesign", "Premiere Pro / After Effects"],
    "Finance et comptabilité": ["SAP", "Sage / Cegid", "Power BI", "VBA"],
    "Ressources humaines": ["SIRH / Workday", "Silae / logiciel de paie", "LinkedIn Recruiter", "Welcome to the Jungle"],
    "Juridique et conformité": ["Dalloz / Lexis", "Doctrine", "Outils de veille réglementaire"],
    "Supply chain, production et qualité": ["SAP / ERP", "WMS", "Lean / Six Sigma", "MES"],
    "Informatique et cybersécurité": ["Git / GitHub", "JavaScript / React", "Java / Spring", "Linux",
                                      "Docker", "Jira", "SIEM / Splunk", "Wireshark"],
    "Conseil et transformation": ["Jira / Confluence", "Miro", "Power BI", "Méthodes agiles / Scrum"],
}

# Exemple de réalisation affiché selon le premier domaine choisi
EXEMPLES_PROJET = {
    DOMAINE_DATA: "Ex. : J'ai fine-tuné CamemBERT pour classer des tickets clients (F1 de 0,87), "
                  "puis je l'ai exposé dans une API conteneurisée avec Docker.",
    "Commerce et vente": "Ex. : J'ai prospecté et signé 12 nouveaux comptes PME en six mois en "
                         "structurant mon pipeline dans HubSpot.",
    "Marketing": "Ex. : J'ai lancé une campagne Google Ads et une séquence d'e-mails qui ont doublé "
                 "le nombre de leads qualifiés en un trimestre.",
    "Communication": "Ex. : J'ai refondu la ligne éditoriale LinkedIn de mon association et fait "
                     "passer l'audience de 800 à 5 000 abonnés.",
    "Design et création": "Ex. : J'ai mené des entretiens utilisateurs puis redessiné sur Figma le "
                          "parcours d'inscription d'une app, réduisant les abandons de 30 %.",
    "Finance et comptabilité": "Ex. : J'ai automatisé le reporting mensuel des coûts sous Excel et "
                               "Power BI, et réduit la clôture de trois jours.",
    "Ressources humaines": "Ex. : J'ai piloté le recrutement de dix alternants : fiches de poste, "
                           "sourcing, entretiens et intégration.",
    "Juridique et conformité": "Ex. : J'ai rédigé les conditions générales d'une start-up et mené sa "
                               "mise en conformité RGPD.",
    "Supply chain, production et qualité": "Ex. : J'ai réorganisé les flux d'un entrepôt avec une "
                                           "démarche Lean et réduit les délais de préparation de 20 %.",
    "Informatique et cybersécurité": "Ex. : J'ai développé une application web React / Node.js "
                                     "avec authentification, tests et déploiement continu.",
    "Conseil et transformation": "Ex. : J'ai cartographié les processus d'un service client et "
                                 "piloté le déploiement d'un nouvel outil auprès de 40 personnes.",
}

ETAPES = [
    ("Faisons connaissance", "Quelques questions rapides pour adapter la suite à votre profil."),
    ("Votre parcours", "L'étape la plus importante : décrivez des tâches concrètes, des méthodes "
                       "et des outils, comme vous le raconteriez en entretien."),
    ("Ce que vous avez déjà fait", "Ces questions sont choisies d'après les métiers qui vous attirent. "
                                   "Oui ou Non, puis une phrase si oui."),
    ("Votre niveau", "Nous avons proposé un niveau d'après vos réponses : ajustez-le si besoin."),
    ("Vos outils", "Cochez ceux que vous avez utilisés en situation réelle."),
    ("Tout est bon ?", "Relisez vos réponses avant de les envoyer."),
]


# --------------------------------------------------------------------------
# Référentiel (data/competences.csv et data/metiers.csv)
# --------------------------------------------------------------------------
@st.cache_data
def charger_referentiel():
    comp = pd.read_csv(COMPETENCES_CSV, sep=";", encoding="utf-8-sig")
    met = pd.read_csv(METIERS_CSV, sep=";", encoding="utf-8-sig")

    blocs = dict(comp.drop_duplicates("BlockID").sort_values("BlockID")[["BlockID", "BlockName"]].values)
    competences = {r.CompetencyID: {"texte": r.Competency, "bloc": r.BlockID} for r in comp.itertuples()}

    def domaine_du_bloc(bid):
        return DOMAINE_DATA if bid in BLOCS_DATA else blocs[bid]

    metiers = {}  # titre -> {"domaine", "coeur": [CompetencyID de poids 2]}
    for r in met.itertuples():
        coeur = [x.split(":")[0] for x in r.RequiredCompetencies.split("|") if x.endswith(":2")]
        blocs_coeur = Counter(competences[c]["bloc"] for c in coeur if competences[c]["bloc"] != BLOC_TRANSVERSE)
        bloc_principal = blocs_coeur.most_common(1)[0][0] if blocs_coeur else BLOC_TRANSVERSE
        metiers[r.JobTitle] = {"domaine": domaine_du_bloc(bloc_principal), "coeur": coeur}

    domaines = list(dict.fromkeys(m["domaine"] for m in metiers.values()))
    return blocs, competences, metiers, domaines


BLOCS, COMPETENCES, METIERS, DOMAINES = charger_referentiel()


@st.cache_data
def mots_cles_par_domaine() -> dict[str, list[str]]:
    """Mots-clés du référentiel regroupés par domaine (pour deviner les domaines d'un profil importé)."""
    comp = pd.read_csv(COMPETENCES_CSV, sep=";", encoding="utf-8-sig")
    res = defaultdict(set)
    for r in comp.itertuples():
        if r.BlockID != BLOC_TRANSVERSE:
            domaine = DOMAINE_DATA if r.BlockID in BLOCS_DATA else BLOCS[r.BlockID]
            res[domaine].update(k.strip().lower() for k in str(r.Keywords).split(",") if len(k.strip()) > 2)
    return {d: sorted(v) for d, v in res.items()}


def charger_reponses() -> list[dict]:
    if not os.path.exists(REPONSES_JSON):
        return []
    with open(REPONSES_JSON, encoding="utf-8") as f:
        return json.load(f)


# Mode test (http://localhost:8501/?dev=1) : permet de recharger une réponse enregistrée.
# Désactivé par défaut car il affiche les réponses des autres personnes.
MODE_DEV = st.query_params.get("dev") == "1"


@st.cache_resource(show_spinner=False)
def charger_moteur():
    return MoteurSBERT(charger_competences(COMPETENCES_CSV), charger_metiers(METIERS_CSV),
                       dossier_embeddings=os.path.join(BASE_DIR, "moteur_nlp", "embeddings"))


def sauvegarder(reponse: dict):
    """Ajoute la réponse au CSV (une ligne par personne) et au JSON (liste)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    ligne = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
             for k, v in reponse.items()}
    pd.DataFrame([ligne]).to_csv(REPONSES_CSV, mode="a", index=False,
                                 header=not os.path.exists(REPONSES_CSV), encoding="utf-8")
    toutes = []
    if os.path.exists(REPONSES_JSON):
        with open(REPONSES_JSON, encoding="utf-8") as f:
            toutes = json.load(f)
    toutes.append(reponse)
    with open(REPONSES_JSON, "w", encoding="utf-8") as f:
        json.dump(toutes, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------
# État du questionnaire
# --------------------------------------------------------------------------
# Les réponses vivent dans st.session_state sous des clés « q_… ». Streamlit efface
# l'état d'un widget qui n'est plus affiché : on le ré-assigne à chaque exécution
# pour conserver les réponses quand on passe d'une étape à l'autre.
for _k in [k for k in st.session_state if k.startswith("q_")]:
    st.session_state[_k] = st.session_state[_k]

DEFAUTS = {"q_nom": "", "q_formation": "", "q_situation": None, "q_xp": None,
           "q_domaines": [], "q_metiers": [], "q_experience": "", "q_projet": "",
           "q_poste_vise": "", "q_autres_outils": ""}
for _k, _v in DEFAUTS.items():
    st.session_state.setdefault(_k, _v)
st.session_state.setdefault("etape", 0)


def val(cle: str):
    return st.session_state.get(f"q_{cle}")


def slug(texte: str) -> str:
    return re.sub(r"\W+", "_", texte.lower()).strip("_")


def metiers_cibles() -> list[str]:
    """Pour chaque domaine choisi : les métiers cochés, ou tout le domaine si aucun n'est coché."""
    cibles = []
    for d in val("domaines") or []:
        du_domaine = [m for m, info in METIERS.items() if info["domaine"] == d]
        coches = [m for m in val("metiers") or [] if m in du_domaine]
        cibles += coches or du_domaine
    return cibles


def competences_guidees() -> list[str]:
    """Compétences clés des métiers ciblés, réparties équitablement entre les domaines choisis."""
    score = Counter(c for m in metiers_cibles() for c in METIERS[m]["coeur"]
                    if COMPETENCES[c]["bloc"] != BLOC_TRANSVERSE)
    par_domaine = defaultdict(list)
    for c, _ in score.most_common():
        bid = COMPETENCES[c]["bloc"]
        par_domaine[DOMAINE_DATA if bid in BLOCS_DATA else BLOCS[bid]].append(c)
    files = [par_domaine[d] for d in val("domaines") or [] if par_domaine[d]]
    choisies = []
    while files and len(choisies) < NB_GUIDEES:  # tourniquet entre domaines
        for f in list(files):
            if f and len(choisies) < NB_GUIDEES:
                choisies.append(f.pop(0))
            if not f:
                files.remove(f)
    return choisies


def blocs_likert() -> list[int]:
    """Blocs les plus présents dans les métiers ciblés, plus le bloc transverse."""
    score = Counter(COMPETENCES[c]["bloc"] for m in metiers_cibles() for c in METIERS[m]["coeur"])
    score.pop(BLOC_TRANSVERSE, None)
    return [b for b, _ in score.most_common(NB_LIKERT)] + [BLOC_TRANSVERSE]


def outils_proposes() -> list[str]:
    outils = [o for d in val("domaines") or [] for o in OUTILS_PAR_DOMAINE.get(d, [])]
    return list(dict.fromkeys(outils + OUTILS_COMMUNS))


def question_guidee(cid: str) -> str:
    texte = re.sub(r"\s*\([^)]*\)", "", COMPETENCES[cid]["texte"]).strip()
    return f"Avez-vous déjà eu à {texte[0].lower()}{texte[1:]} ?"


def textes_libres() -> list[str]:
    textes = [val("experience"), val("projet"), val("poste_vise")]
    textes += [val(f"gd_{c}") for c in competences_guidees() if val(f"g_{c}") == "Oui"]
    return [t.strip() for t in textes if t and t.strip()]


def nb_mots_parcours() -> int:
    return sum(len((val(c) or "").split()) for c in ("experience", "projet", "poste_vise"))


# --- Navigation (callbacks exécutés avant le rendu : pas de double clic) -----
def erreurs_etape(etape: int) -> list[str]:
    err = []
    if etape == 0:
        if not val("situation"):
            err.append("Indiquez votre situation actuelle.")
        if not val("xp"):
            err.append("Indiquez votre niveau d'expérience.")
        if not val("domaines"):
            err.append("Choisissez au moins un domaine qui vous attire.")
    elif etape == 1 and nb_mots_parcours() < MOTS_MIN:
        err.append(f"Encore {MOTS_MIN - nb_mots_parcours()} mots environ : détaillez un peu plus votre parcours.")
    elif etape == 2 and any(not val(f"g_{c}") for c in competences_guidees()):
        err.append("Répondez à chaque question par Oui ou Non.")
    return err


def aller_a(etape: int):
    st.session_state.etape = etape
    st.session_state.erreurs = []
    st.session_state.scroll = True


def suivant():
    err = erreurs_etape(st.session_state.etape)
    if err:
        st.session_state.erreurs = err
    else:
        aller_a(st.session_state.etape + 1)


def reinitialiser_outils():
    """Relance la détection automatique des outils à l'étape 5."""
    for k in [k for k in st.session_state if k.startswith("q_out_")]:
        del st.session_state[k]
    st.session_state.pop("outils_detectes", None)


CHAMPS_IMPORT = {"formation": "formation", "situation": "situation", "xp": "expérience",
                 "domaines": "domaines", "experience": "parcours", "projet": "réalisation"}


def importer_linkedin():
    texte = st.session_state.get("import_texte") or ""
    fichier = st.session_state.get("import_pdf")
    if fichier is not None:
        try:
            texte = lire_pdf(fichier) + "\n" + texte
        except ImportError:
            st.session_state.import_msg = (
                "warning", "La lecture des PDF nécessite pypdf (`pip install pypdf`). "
                           "En attendant, collez le texte de votre profil dans le champ ci-dessus.")
            return
        except Exception:
            st.session_state.import_msg = ("warning", "Ce PDF est illisible. Collez plutôt le texte du profil.")
            return
    if not texte.strip():
        st.session_state.import_msg = ("warning", "Ajoutez votre PDF LinkedIn ou collez le texte de votre profil.")
        return

    profil = analyser_profil(texte, mots_cles_par_domaine())
    remplis = [nom for champ, nom in CHAMPS_IMPORT.items() if champ in profil]
    for champ in CHAMPS_IMPORT:
        if champ in profil:
            st.session_state[f"q_{champ}"] = profil[champ]
    st.session_state.competences_linkedin = profil.get("competences_linkedin", "")
    reinitialiser_outils()
    if remplis:
        st.session_state.import_msg = ("success", f"Pré-rempli : {', '.join(remplis)}. Vérifiez et complétez.")
    else:
        st.session_state.import_msg = ("warning", "Aucune section LinkedIn reconnue (Expérience, Formation…).")


def reprendre_reponse(aller_au_recap: bool):
    """Mode test : recharge une réponse de data/reponses.json dans le questionnaire."""
    r = next(x for x in charger_reponses() if x["id"] == st.session_state.dev_reponse)
    for k in [k for k in st.session_state if k.startswith("q_")]:
        del st.session_state[k]
    st.session_state.pop("outils_detectes", None)

    champs = {"nom": "nom", "formation": "formation", "situation": "situation", "xp": "experience_annees",
              "domaines": "domaines", "metiers": "metiers_attirants", "experience": "experience",
              "projet": "projet", "poste_vise": "poste_vise", "autres_outils": "autres_outils"}
    for champ, cle in champs.items():
        st.session_state[f"q_{champ}"] = r.get(cle) or DEFAUTS[f"q_{champ}"]
    for cid, g in (r.get("guidees") or {}).items():
        if g.get("reponse") in ("Oui", "Non"):
            st.session_state[f"q_g_{cid}"] = g["reponse"]
            st.session_state[f"q_gd_{cid}"] = g.get("detail") or ""
    bloc_de = {nom: bid for bid, nom in BLOCS.items()}
    for nom, niveau in (r.get("likert") or {}).items():
        if nom in bloc_de and niveau in NIVEAUX:
            st.session_state[f"q_lk_{bloc_de[nom]}"] = niveau
    for o in outils_proposes():
        st.session_state[f"q_out_{slug(o)}"] = o in (r.get("outils") or [])
    st.session_state.outils_detectes = True

    aller_a(len(ETAPES) - 1 if aller_au_recap else 0)
    st.session_state.import_msg = ("success", f"Réponse {r['id']} rechargée.")


def envoyer():
    reponse = {
        "id": uuid.uuid4().hex[:8],
        "date": datetime.now().isoformat(timespec="seconds"),
        "nom": val("nom"),
        "formation": val("formation"),
        "situation": val("situation"),
        "experience_annees": val("xp"),
        "domaines": val("domaines"),
        "metiers_attirants": [m for m in val("metiers") if METIERS[m]["domaine"] in val("domaines")],
        "experience": val("experience"),
        "projet": val("projet"),
        "poste_vise": val("poste_vise"),
        "guidees": {c: {"competence": COMPETENCES[c]["texte"], "reponse": val(f"g_{c}"),
                        "detail": (val(f"gd_{c}") or "") if val(f"g_{c}") == "Oui" else ""}
                    for c in competences_guidees()},
        "likert": {BLOCS[b]: val(f"lk_{b}") for b in blocs_likert()},
        "outils": [o for o in outils_proposes() if val(f"out_{slug(o)}")],
        "autres_outils": val("autres_outils"),
        "textes_libres": textes_libres(),  # tous les textes, prêts pour SBERT
    }
    cibles = metiers_cibles()
    sauvegarder(reponse)
    st.session_state.clear()
    st.session_state.soumis = reponse["id"]
    st.session_state.reponse = reponse
    st.session_state.cibles = cibles
    st.session_state.scroll = True


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------
CSS = """
<style>
#MainMenu, footer, header, [data-testid="stDecoration"] { display: none !important; }
.block-container { max-width: 680px; padding-top: 2.2rem; padding-bottom: 3rem; }
.pia-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: .9rem; }
.pia-logo { font-weight: 800; font-size: 1.15rem; color: #1E1B3A; letter-spacing: -.01em; }
.pia-logo b { color: #4F46E5; }
.pia-count { color: #8A87A3; font-size: .85rem; }
.pia-prog { display: flex; gap: 6px; margin-bottom: 2rem; }
.pia-prog span { flex: 1; height: 5px; border-radius: 99px; background: #E4E6F1; transition: background .3s; }
.pia-prog span.done { background: #A5A0F5; }
.pia-prog span.on { background: #4F46E5; }
.pia-title { font-size: 1.75rem; font-weight: 700; color: #1E1B3A; margin: 0 0 .35rem; line-height: 1.25; }
.pia-sub { color: #6B6888; margin: 0 0 1.4rem; }
.pia-q { font-weight: 600; color: #1E1B3A; margin: 1.2rem 0 .15rem; }
.pia-hint { color: #8A87A3; font-size: .87rem; margin-bottom: .4rem; }
.pia-tag { display: inline-block; background: #EEF0FF; color: #4F46E5; font-size: .72rem; font-weight: 600;
           border-radius: 99px; padding: .05rem .55rem; margin-left: .4rem; vertical-align: middle; }
.pia-note { background: #F1F0FF; border-radius: 12px; padding: .7rem .9rem; color: #4A4570; font-size: .9rem;
            margin-bottom: .6rem; }
.pia-recap { border-top: 1px solid #ECEEF5; padding: .8rem 0; }
.pia-recap h4 { font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #8A87A3;
                margin: 0 0 .3rem; padding: 0; }
.pia-recap p { margin: 0; color: #1E1B3A; }
.pia-merci { text-align: center; padding: 3rem 0 1rem; }
.pia-merci .rond { width: 64px; height: 64px; border-radius: 50%; background: #EEF0FF; color: #4F46E5;
                   font-size: 2rem; display: flex; align-items: center; justify-content: center; margin: 0 auto 1rem; }
div[data-testid="stTextArea"] textarea { border-radius: 12px; }
.stButton button { border-radius: 12px; padding: .55rem 1rem; font-weight: 600; }
</style>
"""

SCRIPT_HAUT_DE_PAGE = """<script>
for (const s of ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', 'section.main']) {
  const e = document.querySelector(s); if (e) e.scrollTo({top: 0, behavior: 'smooth'});
}
window.scrollTo({top: 0, behavior: 'smooth'});
</script>"""


def remonter_en_haut():
    """Remonte la page au changement d'étape, quelle que soit la version de Streamlit."""
    try:  # versions récentes : le script s'exécute directement dans la page
        st.html(SCRIPT_HAUT_DE_PAGE, unsafe_allow_javascript=True)
    except TypeError:  # versions plus anciennes : script dans une iframe invisible
        import streamlit.components.v1 as components
        components.html(SCRIPT_HAUT_DE_PAGE.replace("document.", "window.parent.document.")
                        .replace("window.scrollTo", "window.parent.scrollTo"), height=0)


def entete(etape: int):
    barres = "".join(f'<span class="{"on" if i == etape else "done" if i < etape else ""}"></span>'
                     for i in range(len(ETAPES)))
    titre, sous_titre = ETAPES[etape]
    if etape == 1 and val("nom").strip():
        titre = f"{html.escape(val('nom').strip())}, parlons de votre parcours"
    st.markdown(
        f'<div class="pia-top"><div class="pia-logo">Profil<b>IA</b></div>'
        f'<div class="pia-count">Étape {etape + 1} sur {len(ETAPES)}</div></div>'
        f'<div class="pia-prog">{barres}</div>'
        f'<div class="pia-title">{titre}</div><p class="pia-sub">{sous_titre}</p>',
        unsafe_allow_html=True,
    )


def question(titre: str, conseil: str = "", tag: str = ""):
    tag_html = f'<span class="pia-tag">{tag}</span>' if tag else ""
    hint = f'<div class="pia-hint">{conseil}</div>' if conseil else ""
    st.markdown(f'<div class="pia-q">{titre}{tag_html}</div>{hint}', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Étapes
# --------------------------------------------------------------------------
def bloc_import():
    with st.expander("Gagner du temps : importer mon profil LinkedIn", icon=":material/bolt:"):
        st.caption("Sur LinkedIn, ouvrez votre profil puis « Plus » → « Enregistrer au format PDF ». "
                   "Vous pouvez aussi copier-coller le texte de votre profil.")
        st.file_uploader("PDF LinkedIn", type="pdf", key="import_pdf")
        st.text_area("Ou collez le texte de votre profil", key="import_texte", height=110,
                     placeholder="Expérience\nProduct Owner IA · Entreprise\nsept. 2024 - Présent (1 an 3 mois)\n…")
        st.button("Pré-remplir le questionnaire", on_click=importer_linkedin, icon=":material/download:")

    if MODE_DEV and (reponses := charger_reponses()):
        with st.container(border=True):
            st.caption("Mode test : recharger une réponse enregistrée")
            st.selectbox(
                "Réponse enregistrée", [r["id"] for r in reversed(reponses)], key="dev_reponse",
                label_visibility="collapsed",
                format_func=lambda rid: next(f"{r['id']} · {r.get('nom') or 'anonyme'} · {r['date']}"
                                             for r in reponses if r["id"] == rid),
            )
            c1, c2 = st.columns(2)
            c1.button("Remplir le questionnaire", on_click=reprendre_reponse, args=(False,), key="dev_remplir")
            c2.button("Remplir et aller au récap", on_click=reprendre_reponse, args=(True,), key="dev_recap",
                      type="primary")

    if msg := st.session_state.pop("import_msg", None):
        (st.success if msg[0] == "success" else st.warning)(msg[1])


def etape_profil():
    bloc_import()
    c1, c2 = st.columns(2)
    c1.text_input("Prénom", placeholder="Facultatif", key="q_nom")
    c2.text_input("Formation", placeholder="Ex. : Master 2 NLP, BTS NDRC…", key="q_formation")
    question("Vous êtes actuellement…")
    st.segmented_control("Situation", ["Étudiant·e", "En poste", "En recherche", "En reconversion"],
                         key="q_situation", label_visibility="collapsed")
    question("Votre expérience professionnelle", "Stages, alternance et jobs compris.")
    st.segmented_control("Expérience", ["Aucune", "< 1 an", "1 à 3 ans", "3 à 5 ans", "> 5 ans"],
                         key="q_xp", label_visibility="collapsed")
    question("Quels domaines vous attirent ?", "Plusieurs choix possibles.")
    st.pills("Domaines", DOMAINES, selection_mode="multi", key="q_domaines", label_visibility="collapsed")

    if val("domaines"):  # les métiers n'apparaissent qu'une fois les domaines choisis
        proposes = [m for m, info in METIERS.items() if info["domaine"] in val("domaines")]
        # on retire les métiers d'un domaine désélectionné
        st.session_state.q_metiers = [m for m in val("metiers") if m in proposes]
        question("Des métiers en particulier ?",
                 "Facultatif : laissez vide si vous hésitez, nous couvrirons tout le domaine.")
        st.pills("Métiers", proposes, selection_mode="multi", key="q_metiers", label_visibility="collapsed")


def etape_parcours():
    if val("situation") == "En reconversion":
        titre, conseil = ("Votre métier actuel ou précédent",
                          "Vos missions, vos responsabilités, et ce qui pourrait vous servir dans votre futur métier.")
    elif val("xp") == "Aucune":
        titre, conseil = ("Ce que vous avez appris et pratiqué",
                          "Cours, projets d'école, associations, projets personnels : qu'avez-vous fait concrètement ?")
    else:
        titre, conseil = ("Vos expériences professionnelles et académiques",
                          "Stages, alternance, emplois : quelles missions avez-vous menées concrètement ?")
    question(titre, conseil)
    st.text_area(titre, key="q_experience", height=130, label_visibility="collapsed",
                 placeholder="Ex. : En alternance, je préparais les propositions commerciales, "
                             "je suivais les clients dans le CRM et j'analysais les ventes sur Excel.")

    question("La réalisation dont vous êtes le plus fier·e",
             "Le contexte, ce que vous avez fait, avec quels outils, et le résultat obtenu.")
    st.text_area("Réalisation", key="q_projet", height=130, label_visibility="collapsed",
                 placeholder=EXEMPLES_PROJET.get(val("domaines")[0], ""))

    metiers = [m for m in val("metiers") if METIERS[m]["domaine"] in val("domaines")]
    if metiers:
        noms = ", ".join(metiers[:-1]) + (" ou " if len(metiers) > 1 else "") + metiers[-1]
        titre = f"Qu'est-ce qui vous attire dans le métier de {noms} ?"
    else:
        titre = f"Ce que vous aimeriez faire au quotidien en {' / '.join(val('domaines')).lower()}"
    question(titre, "Les missions qui vous motivent, celles que vous préférez éviter, le type d'équipe recherché.")
    st.text_area("Poste visé", key="q_poste_vise", height=110, label_visibility="collapsed",
                 placeholder="Ex. : J'aime être au contact des gens et convaincre ; je préfère éviter "
                             "les tâches répétitives derrière un écran.")

    n = nb_mots_parcours()
    etat = "✓ Parfait" if n >= MOTS_CIBLE else "Bien, encore un peu ?" if n >= MOTS_MIN else "Continuez…"
    st.progress(min(n / MOTS_CIBLE, 1.0), text=f"{n} mots · {etat}")


def etape_guidees():
    debutant = val("xp") == "Aucune" or val("situation") == "Étudiant·e"
    if debutant:
        st.markdown('<div class="pia-note">Les cours, stages, associations et projets personnels comptent aussi.</div>',
                    unsafe_allow_html=True)
    for c in competences_guidees():
        question(question_guidee(c))
        st.segmented_control(c, ["Oui", "Non"], key=f"q_g_{c}", label_visibility="collapsed")
        if val(f"g_{c}") == "Oui":
            st.text_area(c, key=f"q_gd_{c}", height=80, label_visibility="collapsed",
                         placeholder="En une ou deux phrases : dans quel contexte, et comment ?")


def etape_niveaux():
    guidees = competences_guidees()
    for i, b in enumerate(blocs_likert()):
        cle = f"q_lk_{b}"
        if cle not in st.session_state:  # niveau proposé d'après les questions guidées
            reponses = [val(f"g_{c}") for c in guidees if COMPETENCES[c]["bloc"] == b]
            st.session_state[cle] = 3 if "Oui" in reponses else 1 if "Non" in reponses else 2
        question(BLOCS[b], tag="clé pour vos métiers" if i < 2 else "")
        st.select_slider(BLOCS[b], options=list(NIVEAUX), key=cle, label_visibility="collapsed",
                         format_func=lambda n: f"{n} · {NIVEAUX[n]}")


def etape_outils():
    outils = outils_proposes()
    texte = " ".join(textes_libres()) + " " + st.session_state.get("competences_linkedin", "")
    detectes = []
    for o in outils:
        cle = f"q_out_{slug(o)}"
        if cle not in st.session_state:  # pré-cochage d'après les textes libres
            motif = "|".join(re.escape(v.strip()) for v in o.split("/"))
            st.session_state[cle] = bool(re.search(rf"\b(?:{motif})\b", texte, re.I))
            if st.session_state[cle]:
                detectes.append(o)
    if detectes or st.session_state.get("outils_detectes"):
        st.session_state.outils_detectes = True
        st.markdown('<div class="pia-note">✨ Nous avons pré-coché les outils cités dans vos réponses. '
                    'Vérifiez et complétez.</div>', unsafe_allow_html=True)
    colonnes = st.columns(2)
    for i, o in enumerate(outils):
        colonnes[i % 2].checkbox(o, key=f"q_out_{slug(o)}")
    question("Autres outils")
    st.text_input("Autres outils", key="q_autres_outils", label_visibility="collapsed",
                  placeholder="Ex. : Zapier, Shopify, Qonto…")


def etape_recap():
    def ligne(titre: str, contenu: str, etape: int):
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        texte = html.escape(contenu).replace("\n", "<br>") or "—"
        c1.markdown(f'<div class="pia-recap"><h4>{titre}</h4><p>{texte}</p></div>', unsafe_allow_html=True)
        c2.button("Modifier", key=f"mod_{slug(titre)}", on_click=aller_a, args=(etape,), type="tertiary")

    metiers = [m for m in val("metiers") if METIERS[m]["domaine"] in val("domaines")]
    ligne("Profil", " · ".join(x for x in [val("situation"), f"expérience : {val('xp')}", val("formation")] if x), 0)
    ligne("Domaines et métiers", ", ".join(val("domaines")) + ("\n" + ", ".join(metiers) if metiers else ""), 0)
    ligne("Parcours", f"{nb_mots_parcours()} mots rédigés", 1)
    oui = sum(val(f"g_{c}") == "Oui" for c in competences_guidees())
    ligne("Expériences", f"{oui} expérience(s) confirmée(s) sur {len(competences_guidees())}", 2)
    ligne("Niveaux", "\n".join(f"{BLOCS[b]} : {NIVEAUX[val(f'lk_{b}')]}" for b in blocs_likert()), 3)
    outils = [o for o in outils_proposes() if val(f"out_{slug(o)}")]
    ligne("Outils", ", ".join(outils + ([val("autres_outils")] if val("autres_outils") else [])), 4)


# --------------------------------------------------------------------------
# Graphiques des résultats (Plotly)
# --------------------------------------------------------------------------
# Palette : une seule teinte pour une série unique, trois teintes catégorielles fixes
# pour les termes du score, et une rampe bleue (clair -> foncé) pour la heatmap.
BLEU, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMPE_BLEUE = ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
ENCRE, ENCRE_2, GRILLE = "#1E1B3A", "#6B6888", "#E4E6F1"


def _mise_en_page(fig: go.Figure, hauteur: int) -> go.Figure:
    fig.update_layout(height=hauteur, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=ENCRE, size=12),
                      hoverlabel=dict(bgcolor="white", font_color=ENCRE))
    return fig


def _court(texte: str, n: int = 45) -> str:
    return texte if len(texte) <= n else texte[: n - 1] + "…"


def radar_profil(blocs: pd.DataFrame, axes: list[str]) -> go.Figure:
    """Score Sᵢ de chaque bloc : moyenne des scores de ses compétences."""
    r = [float(blocs.at[b, "score"]) for b in axes]
    fig = go.Figure(go.Scatterpolar(
        r=r + r[:1], theta=axes + axes[:1], fill="toself", fillcolor="rgba(42,120,214,.18)",
        line=dict(color=BLEU, width=2), marker=dict(size=8, color=BLEU),
        hovertemplate="%{theta}<br>Score du bloc : %{r:.0%}<extra></extra>"))
    fig.update_layout(showlegend=False, polar=dict(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(range=[0, 1], tickformat=".0%", tickfont=dict(color=ENCRE_2, size=10),
                        gridcolor=GRILLE, linecolor=GRILLE),
        angularaxis=dict(gridcolor=GRILLE, linecolor=GRILLE, tickfont=dict(size=11))))
    fig = _mise_en_page(fig, 380)
    fig.update_layout(margin=dict(l=70, r=70, t=30, b=30))
    return fig


def barres_metiers(met: pd.DataFrame, n: int = 8) -> go.Figure:
    """Score final des n premiers métiers, décomposé selon la formule
    score = 0,75 × couverture + 0,15 × intérêt + 0,10 × affinité."""
    top = met.head(n).iloc[::-1]  # le 1er en haut
    termes = [("Couverture des compétences", POIDS_COUVERTURE * top["couverture"], BLEU),
              ("Intérêt déclaré", POIDS_INTERET * top["interet"], ORANGE),
              ("Affinité avec le poste visé", POIDS_AFFINITE * top["affinite"], AQUA)]
    fig = go.Figure([go.Bar(y=top["JobTitle"], x=v, name=nom, orientation="h",
                            marker=dict(color=c, line=dict(color="white", width=2)),
                            hovertemplate="%{y}<br>" + nom + " : %{x:.0%}<extra></extra>")
                     for nom, v, c in termes])
    fig.add_trace(go.Scatter(y=top["JobTitle"], x=top["score"], mode="text", text=[f"{s:.0%}" for s in top["score"]],
                             textposition="middle right", textfont=dict(color=ENCRE_2), showlegend=False,
                             hoverinfo="skip"))
    fig.update_layout(barmode="stack", bargap=0.35, legend=dict(orientation="h", y=-0.12, x=0),
                      xaxis=dict(tickformat=".0%", gridcolor=GRILLE, range=[0, max(top["score"].max() * 1.15, 0.1)]),
                      yaxis=dict(automargin=True))
    return _mise_en_page(fig, 70 + 38 * len(top))


def barres_blocs_metier(blocs: pd.DataFrame) -> go.Figure:
    """Couverture Sᵢ de chaque bloc requis par le métier ; Wᵢ (poids du bloc) dans l'étiquette."""
    b = blocs.iloc[::-1]
    etiquettes = [f"{nom}  (W={w:g})" for nom, w in zip(b.index, b["W"])]
    fig = go.Figure(go.Bar(y=etiquettes, x=b["S"], orientation="h", marker=dict(color=BLEU),
                           text=[f"{s:.0%}" for s in b["S"]], textposition="outside",
                           textfont=dict(color=ENCRE_2),
                           hovertemplate="%{y}<br>Sᵢ = %{x:.0%}<extra></extra>"))
    fig.update_layout(bargap=0.4, xaxis=dict(range=[0, 1.1], tickformat=".0%", gridcolor=GRILLE),
                      yaxis=dict(automargin=True))
    return _mise_en_page(fig, 50 + 34 * len(b))


def heatmap_similarites(sim: pd.DataFrame) -> go.Figure:
    """Cosinus SBERT entre chaque phrase de l'utilisateur et les compétences les mieux scorées."""
    fig = go.Figure(go.Heatmap(
        z=sim.values, x=[_court(c, 30) for c in sim.columns], y=[_court(p) for p in sim.index],
        customdata=[[[p, c] for c in sim.columns] for p in sim.index],
        colorscale=[[i / (len(RAMPE_BLEUE) - 1), c] for i, c in enumerate(RAMPE_BLEUE)],
        xgap=2, ygap=2, colorbar=dict(title="cosinus", thickness=10),
        hovertemplate="« %{customdata[0]} »<br>%{customdata[1]}<br>cosinus = %{z:.2f}<extra></extra>"))
    fig.update_layout(xaxis=dict(tickangle=-40, automargin=True), yaxis=dict(automargin=True, autorange="reversed"))
    return _mise_en_page(fig, 160 + 30 * len(sim))


def axes_radar(blocs: pd.DataFrame, blocs_cibles: list[str]) -> list[str]:
    """Blocs utiles aux métiers visés + blocs où l'utilisateur a marqué des points (3 à 8 axes)."""
    axes = [b for b in blocs_cibles if b in blocs.index]
    axes += [b for b in blocs[blocs["score"] >= 0.2].index if b not in axes]
    axes += [b for b in blocs.index if b not in axes][: max(0, 3 - len(axes))]
    return axes[:8]


# --------------------------------------------------------------------------
# Écran de résultats
# --------------------------------------------------------------------------
def calculer_resultats(reponse: dict, cibles: list[str]):
    moteur = charger_moteur()
    comp = scorer_competences(moteur, reponse)
    met = scorer_metiers(moteur, reponse, cibles, comp)
    # Matrice phrases x compétences, pour montrer d'où viennent les scores sémantiques.
    phrases = phrases_affirmatives(textes_competences_reponse(reponse))
    sim = None
    if phrases:
        top = comp.sort_values("score_ouvert", ascending=False).head(10).index
        cols = moteur.competences["CompetencyID"].tolist()
        s = moteur.similarites(phrases)[:, [cols.index(c) for c in top]]
        sim = pd.DataFrame(s, index=phrases, columns=comp.loc[top, "Competency"])
    return comp, met, sim


def afficher_resultats():
    reponse = st.session_state.reponse
    if "resultats" not in st.session_state:
        with st.spinner("Analyse de votre profil…"):
            st.session_state.resultats = calculer_resultats(reponse, st.session_state.cibles)
    comp, met, sim = st.session_state.resultats
    blocs = scores_blocs(comp)
    blocs_cibles = list((reponse.get("likert") or {}).keys())  # blocs jugés utiles pour les métiers visés

    # 1. Synthèse du profil
    question("Votre profil en un coup d'œil")
    for phrase in synthese_profil(blocs, comp, blocs_cibles):
        st.markdown(phrase)
    st.plotly_chart(radar_profil(blocs, axes_radar(blocs, blocs_cibles)), config={"displayModeBar": False})
    st.caption("Score d'un bloc = moyenne des scores de ses compétences. Chaque score de compétence combine "
               f"vos réponses fermées ({POIDS_FERME:.0%}) et la similarité sémantique de vos textes ({POIDS_OUVERT:.0%}).")

    # 2. Top 3 des métiers
    question("Les métiers qui vous correspondent le mieux")
    for rang, m in enumerate(met.head(3).itertuples(), start=1):
        with st.container(border=True):
            st.markdown(f"**{rang}. {m.JobTitle}**")
            st.progress(min(m.score, 1.0), text=f"Score : {m.score:.0%} · compétences {m.couverture:.0%}")
            st.caption(m.Description)
            st.markdown(expliquer_metier(m, comp, rang))
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Vos atouts**")
                for c in m.acquises[:3] or []:
                    st.markdown(f"- {comp.at[c, 'Competency']}")
                if not m.acquises:
                    st.caption("Aucune compétence requise n'est encore acquise.")
            with c2:
                if m.manquantes:
                    st.markdown("**À développer**")
                    for c in m.manquantes[:3]:
                        st.markdown(f"- {comp.at[c, 'Competency']}")
            with st.expander("Couverture par bloc de compétences"):
                st.plotly_chart(barres_blocs_metier(m.blocs), config={"displayModeBar": False},
                                key=f"blocs_{m.JobID}")
                st.caption("Sᵢ = couverture des compétences du bloc requises par ce métier ; Wᵢ = somme de leurs "
                           "poids (2 = compétence clé, 1 = utile). Couverture = Σ Wᵢ·Sᵢ / (Σ Wᵢ + 2), "
                           "le +2 pénalisant les métiers décrits par très peu de compétences.")

    # 3. Comparaison des métiers et détail du calcul
    question("Comparaison des métiers")
    st.plotly_chart(barres_metiers(met), config={"displayModeBar": False})
    st.caption(f"Score = {POIDS_COUVERTURE:g} × couverture + {POIDS_INTERET:g} × intérêt déclaré "
               f"+ {POIDS_AFFINITE:g} × affinité sémantique entre votre poste idéal et la description du métier.")

    with st.expander("Comment l'analyse sémantique a lu vos réponses"):
        if sim is not None:
            st.markdown("Chaque phrase de vos textes est encodée par **SBERT** "
                        "(`paraphrase-multilingual-MiniLM-L12-v2`) puis comparée, par **similarité cosinus**, "
                        "aux 122 compétences du référentiel. Voici les 10 compétences les plus proches :")
            st.plotly_chart(heatmap_similarites(sim), config={"displayModeBar": False})
            st.caption("Les phrases négatives (« je n'ai jamais… ») sont écartées avant l'encodage, "
                       "car SBERT distingue mal la négation.")
        detail = comp.sort_values("score", ascending=False).head(12)
        st.dataframe(
            detail.rename(columns={"Competency": "Compétence", "BlockName": "Bloc", "score_ferme": "Réponses fermées",
                                   "score_ouvert": "Textes (SBERT)", "score": "Score", "preuve": "Phrase la plus proche"})
                  [["Compétence", "Bloc", "Réponses fermées", "Textes (SBERT)", "Score", "Phrase la plus proche"]],
            hide_index=True, column_config={c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
                                            for c in ["Réponses fermées", "Textes (SBERT)", "Score"]})


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="ProfilIA", page_icon="🧭", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
if st.session_state.pop("scroll", False):
    remonter_en_haut()

if st.session_state.get("soumis"):
    st.markdown(
        '<div class="pia-top"><div class="pia-logo">Profil<b>IA</b></div></div>'
        '<div class="pia-merci"><div class="rond">✓</div>'
        '<div class="pia-title">Merci, c\'est envoyé !</div>'
        f'<p class="pia-sub">Vos réponses sont enregistrées. Référence : <b>{st.session_state.soumis}</b></p></div>',
        unsafe_allow_html=True,
    )
    afficher_resultats()
    if st.button("Remplir un nouveau questionnaire", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    st.stop()

etape = st.session_state.etape
entete(etape)
[etape_profil, etape_parcours, etape_guidees, etape_niveaux, etape_outils, etape_recap][etape]()

st.write("")
for e in st.session_state.get("erreurs", []):
    st.warning(e)

gauche, droite = st.columns(2)
if etape > 0:
    gauche.button("← Retour", on_click=aller_a, args=(etape - 1,), use_container_width=True)
if etape < len(ETAPES) - 1:
    droite.button("Continuer →", on_click=suivant, type="primary", use_container_width=True)
else:
    droite.button("Envoyer mes réponses", on_click=envoyer, type="primary", use_container_width=True)
