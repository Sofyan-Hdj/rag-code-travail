# Plan de soutenance (10 min + 5 min de questions)

Tout le monde doit parler : découpage proposé pour 4 personnes (à fusionner si vous êtes 3).

| Temps | Qui | Contenu | Support |
|---|---|---|---|
| 0:00–1:00 | Personne 1 | Problème : un salarié ou un employeur veut une réponse sourcée sur son contrat. Périmètre : Livre II, T. I–IV | 1 slide |
| 1:00–3:00 | Personne 1 | Données : LEGI / data.gouv.fr, sélection de 456 articles, analyse (médiane 65 mots, 2008 / 2017-18 / 2025), nettoyage (`texteHtml`, artefacts), chunking par article + en-tête | `DATA_CARD.md`, `corpus_stats.json` |
| 3:00–5:00 | Personne 2 | Architecture : BM25 + bge-m3 → RRF → reranker → agent Mistral NeMo 12B + 4 outils → JSON validé, filtre des citations | schéma du README |
| 5:00–7:30 | Personne 3 | Démo live (ou vidéo de secours) : 1 question simple, 1 calcul avec outil, 1 question hors corpus (abstention), 1 injection | Streamlit, panneau « Trace » |
| 7:30–9:30 | Personne 4 | Résultats : ablation retrieval (BM25 vs dense vs hybride vs rerank), rag vs agent, justesse, abstention, latence p50/p95, coût équivalent API ; **2-3 échecs expliqués** (q003 seuil, q014 tableau aplati, q043 injection qui trompe aussi le juge) | `retrieval_ablation.md`, `report.md` |
| 9:30–10:00 | Personne 4 | Risques résiduels et suites possibles (partie réglementaire, conventions collectives, juge indépendant) | README |

Questions probables du jury :
- *Pourquoi un article par chunk ?* Unité de citation, médiane de 65 mots, en-tête pour le contexte ; découpage seulement au-delà de 300 mots.
- *Le reranker sert-il vraiment ?* Montrer la ligne `hybrid` vs `hybrid_rerank` de l'ablation, avec son coût en latence.
- *Comment évitez-vous les hallucinations ?* Schéma JSON, citations limitées aux articles vus (test L9999-1), abstention mesurée.
- *Le juge est-il fiable ?* Même modèle donc biaisé ; échantillon relu à la main (faites-le et donnez le taux d'accord).
- *Pourquoi l'agent ?* Références croisées (`lire_article`), reformulation, calculs déterministes. Montrer s'il bat le mode `rag` ou non, et dire honnêtement s'il ne le bat pas.
