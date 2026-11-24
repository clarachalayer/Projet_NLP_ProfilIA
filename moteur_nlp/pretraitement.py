"""
Prétraitement des textes (référentiel et réponses utilisateur).

Choix de conception :
- Le MÊME nettoyage est appliqué au référentiel et aux réponses : si les deux côtés
  ne sont pas traités pareil, la similarité mesure en partie le prétraitement
  au lieu du sens.
- On ne retire PAS les mots vides pour SBERT : le modèle s'appuie sur le contexte
  complet de la phrase ("je n'ai jamais fait de SQL" ≠ "j'ai fait du SQL").
  Les mots vides ne sont retirés que pour la baseline TF-IDF (voir STOPWORDS_FR).
- Les réponses sont découpées en phrases : une réponse libre mélange souvent
  plusieurs compétences, et un seul embedding pour tout le paragraphe les "moyenne"
  et dilue le signal. Phrase par phrase, chaque compétence trouve sa meilleure preuve.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

_URL = re.compile(r"https?://\S+|www\.\S+")
# Caractères conservés : lettres (y compris accentuées), chiffres, ponctuation utile,
# et + # pour ne pas casser "C++", "C#".
_HORS_ALPHABET = re.compile(r"[^0-9a-zàâäçéèêëîïôöùûüÿœæ+#'\-\s.,;:!?/()]")
_ESPACES = re.compile(r"\s+")
# Fin de phrase : . ! ? ; suivis d'un espace, retours à la ligne, puces en début d'élément.
_SEPARATEURS = re.compile(r"(?<=[.!?;])\s+|\n+|(?:^|\s)[••\-–]\s+")
LONGUEUR_MIN = 2  # en caractères : on garde une réponse courte comme "Python"


def nettoyer(texte: str) -> str:
    """Minuscules, normalisation Unicode, suppression des URL et caractères parasites."""
    if not isinstance(texte, str):
        return ""
    t = unicodedata.normalize("NFC", texte).lower()
    t = t.replace("’", "'").replace(" ", " ")
    t = _URL.sub(" ", t)
    t = _HORS_ALPHABET.sub(" ", t)
    return _ESPACES.sub(" ", t).strip(" .;,!?:-")


def decouper_en_phrases(texte: str) -> list[str]:
    """Découpe un texte libre en phrases nettoyées (le découpage se fait AVANT le
    nettoyage, sinon les retours à la ligne et les puces seraient déjà perdus)."""
    if not isinstance(texte, str):
        return []
    morceaux = _SEPARATEURS.split(texte)
    phrases = [nettoyer(m.lstrip(" \t-–•*")) for m in morceaux if m]
    return [p for p in phrases if len(p) >= LONGUEUR_MIN]


def pretraiter_reponses(reponses: str | Iterable[str]) -> list[str]:
    """Accepte une réponse ou une liste de réponses ; renvoie la liste des phrases."""
    if isinstance(reponses, str):
        reponses = [reponses]
    phrases: list[str] = []
    for r in reponses:
        phrases.extend(decouper_en_phrases(r))
    return phrases


# Mots vides français pour la baseline TF-IDF uniquement (scikit-learn n'en fournit
# qu'en anglais ; liste volontairement courte et lisible).
STOPWORDS_FR = sorted(set("""
a à afin ai aie aient ainsi alors as au aucun aussi autre aux avais avait avant avec avez
avoir avons ayant beaucoup c ça ce ceci cela celle celles celui ces cet cette chaque chez
ci comme comment d dans de des depuis donc dont du elle elles en encore entre es est et
étaient était été être eu eux fait faire fais fois font ici il ils j je jusqu l la le les
leur leurs lui m ma mais me mes moi mon même n ne ni nos notre nous on ont ou où par pas
pendant peu peut plus pour pourquoi qu quand que quel quelle quelles quels qui s sa sans
se ses si sien son sont sous suis sur t ta te tes toi ton tous tout toute toutes très tu
un une vos votre vous y
""".split()))
