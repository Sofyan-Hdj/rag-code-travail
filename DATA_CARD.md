# Data card — Code du travail, Livre II, Titres I à IV

## Source

| | |
|---|---|
| Jeu de données | **LEGI — Codes, lois et règlements consolidés** (DILA), publié sur data.gouv.fr : https://www.data.gouv.fr/fr/datasets/legi-codes-lois-et-reglements-consolides/ |
| Texte | Code du travail, `LEGITEXT000006072050` |
| Accès utilisé | Extraction JSON quotidienne de LEGI maintenue par la Fabrique numérique des ministères sociaux (paquet npm `@socialgouv/legi-data`, version **2.581.0**, consolidation du **6 novembre 2026**). On ne télécharge que le fichier du Code du travail (~54 Mo). Cela évite de parser le dump XML LEGI complet (plusieurs Go) tout en gardant les identifiants et métadonnées LEGI d'origine. |
| Licence | Licence Ouverte / Open Licence 2.0 (Etalab) |
| Reproductibilité | `uv run python scripts/build_corpus.py` (version figée dans `src/ragct/corpus.py`) |

## Sélection (≈ 500 documents demandés)

**Partie législative > Première partie > Livre II « Le contrat de travail », Titres I à IV**, articles **en vigueur** uniquement (articles `L121x` à `L124x`) :

| Titre | Articles |
|---|---|
| Titre Ier : Champ d'application | 1 |
| Titre II : Formation et exécution du contrat de travail (embauche, période d'essai, télétravail, maternité/paternité, maladie, transfert…) | 175 |
| Titre III : Rupture du CDI (licenciement personnel et économique, démission, rupture conventionnelle, retraite…) | 221 |
| Titre IV : Contrat à durée déterminée | 59 |
| **Total** | **456 articles → 468 chunks** |

Pourquoi ce sous-ensemble : c'est un bloc juridiquement cohérent (« la vie du contrat de travail, de l'embauche à la rupture ») qui couvre les questions les plus fréquentes des salariés et des employeurs. On a exclu le Titre V (travail temporaire) et les parties réglementaires (R/D) pour rester vers 500 documents. Cela permet aussi d'écrire des questions **hors corpus réalistes** (intérim, congés payés, prescription prud'homale), qui sont dans le Code du travail mais pas dans l'index.

## Analyse rapide

- Longueur des articles (mots) : min 8 · médiane 65 · moyenne 88,5 · p90 177 · max 848.
- 10 articles seulement dépassent 300 mots (ex. L1235-3 et son barème, les articles sur le PSE).
- 102 articles ont une *nota* (souvent des dispositions transitoires d'entrée en vigueur).
- 257 articles renvoient à d'autres articles (« article L. 1234-9 ») : d'où l'outil `lire_article` de l'agent.
- Date de début de la version en vigueur : 201 articles datent de la recodification de 2008 ; pics en 2017–2018 (ordonnances Macron : 133 articles) ; 22 articles modifiés depuis 2025 (congé supplémentaire de naissance, mise à la retraite, rupture conventionnelle collective…).

Statistiques complètes : `data/processed/corpus_stats.json`.

## Nettoyage

1. On garde l'état `VIGUEUR` (115 versions abrogées à date différée sont écartées) et un seul article par numéro.
2. On part du champ `texteHtml` plutôt que `texte`, qui aplatit les alinéas : les balises `<p>` donnent les alinéas et les énumérations (1°, 2°…).
3. On normalise les espaces (insécables, multiples) et on corrige les artefacts typographiques (`L. 5123-2 .` → `L. 5123-2.`, `l' article` → `l'article`).
4. Métadonnées gardées : numéro (`doc_id`, ex. `L1234-9`), identifiants LEGIARTI / cid, fil d'Ariane (partie > livre > titre > chapitre > section), date de début de la version en vigueur, dernier texte modificateur, *nota*, références croisées, URL Légifrance.

## Chunking

- **Un article = un chunk.** L'article est l'unité juridique naturelle et l'unité de citation. Avec une médiane de 65 mots, il tient largement dans un chunk et dans la fenêtre du reranker.
- Les articles de plus de 300 mots sont découpés par groupes d'alinéas (sans couper une phrase), avec **un alinéa de recouvrement** → 10 articles donnent 22 chunks.
- Chaque chunk est préfixé par un **en-tête de contexte** : `Code du travail, article L1243-8 — Livre II > Titre IV : CDD > Chapitre III > Section…`. Le numéro et le titre de section deviennent ainsi cherchables, en BM25 comme en dense. Beaucoup d'articles n'ont de sens qu'avec leur section (« Les dispositions du présent chapitre… »).
- Comparaison possible : les jeux « LEGI vectorisé » de la DINUM (Hugging Face `AgentPublic/legi`) découpent eux aussi par article, avec bge-m3. C'est une baseline naturelle si l'équipe veut l'ajouter.

## Limites et risques

- Droit **consolidé à une date** (06/11/2026) : une réforme postérieure n'est pas prise en compte.
- Partie **législative seulement** : beaucoup de montants et de modalités sont fixés par décret (indemnité de licenciement R1234-2, modèles de lettres…). L'assistant doit le dire plutôt que d'inventer.
- Pas de conventions collectives ni de jurisprudence, alors qu'elles changent souvent la réponse en pratique.
- Les tableaux (barème L1235-3) sont aplatis en texte : les petits modèles peuvent mal lire les correspondances ancienneté ↔ montant.
