"""Interface de démo : réponse, sources, trace de l'agent, coût.

    uv run --extra ui streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from ragct.agent import Assistant
from ragct.config import get_settings
from ragct.index import Retriever

st.set_page_config(page_title="Assistant Code du travail", page_icon="⚖️", layout="wide")


@st.cache_resource
def load():
    s = get_settings()
    r = Retriever(s)  # une seule instance : Qdrant local verrouille son dossier
    return s, r, Assistant(s, r)


s, retriever, assistant = load()

st.title("Assistant Code du travail")
st.caption("Livre II, Titres I à IV (formation, exécution, rupture du CDI, CDD) · LEGI / data.gouv.fr · "
           f"LLM `{assistant.llm.model}` · embeddings `{retriever.embedder.model}` · reranker `{retriever.reranker.model}`")
st.warning("Informations générales issues du Code du travail, pas un conseil juridique. "
           "Une convention collective ou le contrat peuvent prévoir des règles plus favorables.", icon="⚠️")

with st.sidebar:
    mode = st.radio("Mode", ["agent", "rag"], help="agent : peut appeler des outils ; rag : un seul appel LLM")
    retrieval_mode = st.selectbox("Retrieval", ["hybrid_rerank", "hybrid", "bm25", "dense"])
    st.markdown("**Exemples**")
    examples = [
        "Quelle est la durée maximale de la période d'essai d'un cadre ?",
        "Je suis licencié après 18 mois d'ancienneté, quel préavis ?",
        "J'ai gagné 20 000 € brut en CDD, combien vaut ma prime de précarité ?",
        "Que prévoit le Code depuis fin 2022 en cas d'abandon de poste ?",
        "Combien de semaines de congés payés par an ?",
    ]
    for ex in examples:
        if st.button(ex, width="stretch"):
            st.session_state["q"] = ex

q = st.text_input("Votre question", key="q")
if q:
    with st.spinner("Recherche et rédaction…"):
        res = assistant.answer(q, mode=mode, retrieval_mode=retrieval_mode)
    t = res.trace.to_dict(s)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Réponse")
        (st.success if res.answerable else st.info)(res.answer)
        st.caption(f"confiance : {res.confidence} · arrêt : {res.stop_reason}")
        for w in res.warnings:
            st.warning(w)
        st.subheader("Sources citées")
        for c in res.citations:
            art = retriever.get_article(c["article"])
            with st.expander(f"{c['article']} — « {c['extrait'][:90]} »"):
                if art:
                    st.caption(" > ".join(art["breadcrumb"][1:]) + f" · en vigueur depuis {art['in_force_since']}")
                    st.write(art["text"])
                    st.markdown(f"[Voir sur Légifrance]({art['url']})")
    with col2:
        st.subheader("Mesures")
        m1, m2, m3 = st.columns(3)
        m1.metric("Latence", f"{t['latency_s']:.1f} s")
        m2.metric("Tokens", f"{t['tokens_in']} → {t['tokens_out']}")
        m3.metric("Coût équiv. API", f"{t['ref_api_cost_usd'] * 1000:.2f} m$")
        st.subheader("Trace de l'agent")
        for e in t["events"]:
            st.text(e)
        with st.expander("Appels LLM"):
            st.dataframe(t["llm_calls"], width="stretch")
        with st.expander("Appels d'outils"):
            st.json(t["tool_calls"])
        with st.expander("Retrieval (rangs BM25 / dense / rerank)"):
            st.json(t["retrieval"])
