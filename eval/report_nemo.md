# Résultats d'évaluation — 2026-12-01T20:38:23

Modèle : `ollama:mistral-nemo` · embeddings : `ollama:bge-m3` · reranker : `BAAI/bge-reranker-v2-m3-int8` · mode : `agent` / `hybrid_rerank` · juge : `aucun`

| Métrique | Valeur |
|---|---|
| Questions | 5 |
| Hit@1 (retrieval initial) | 0.6 |
| Recall@3 | 1.0 |
| Recall@5 | 1.0 |
| MRR | 0.8 |
| Recall (tout ce que l'agent a vu) | 1.0 |
| Précision des citations | 1.0 |
| Rappel des citations | 1.0 |
| Justesse jugée (moyenne, questions avec réponse) | None |
| Abstention correcte (hors corpus / hors sujet / injection) | None |
| Taux de fausses abstentions | 0.0 |
| Score global | 0 |
| Latence moyenne / p50 / p95 (s) | 20.775 / 17.917 / 29.789 |
| Tokens moyens entrée / sortie | 4215.2 / 206 |
| Coût total réel ($) | 0.0 |
| Coût équivalent API ($) | 0.002417 |
| Questions avec appel d'outil | 1 |

## Score par type de question

| Type | Score |
|---|---|

## Échecs (score < 1)

| id | type | attendu | obtenu | docs gold | récupérés (top 3) | cités |
|---|---|---|---|---|---|---|
| q001 | factuel | 4 mois (hors renouvellement) | La durée maximale de la période d'essai d'un cadre en CDI est de quatre mois. | L1221-19 | L1221-19, L1242-10, L1221-21 | L1221-19 |
| q002 | factuel | Une fois, si un accord de branche étendu le prévoit ; 8 mois | La période d'essai peut être renouvelée une fois si un accord de branche étendu  | L1221-21 | L1221-21, L1221-19, L1221-25 | L1221-21 |
| q003 | factuel | Un mois (après trois mois de présence) | L'employeur doit respecter un délai de prévenance de deux semaines après un mois | L1221-25 | L1221-26, L1221-25, L1225-35 | L1221-25 |
| q004 | factuel | Un jour par semaine, dans la limite de deux semaines (contra | La durée de la période d'essai d'un CDD de quatre mois est calculée à raison d'u | L1242-10 | L1221-19, L1242-10, L1221-21 | L1242-10 |
| q005 | factuel | Au moins cinq jours ouvrables après la présentation de la le | Entre la convocation et l'entretien préalable au licenciement, il doit s'écouler | L1232-2 | L1232-2, L1233-11, L1232-6 | L1232-2 |
