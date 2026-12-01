"""Téléchargement, sélection, nettoyage et découpage (chunking) du corpus.

Source : base LEGI (codes consolidés) publiée sur data.gouv.fr par la DILA
https://www.data.gouv.fr/fr/datasets/legi-codes-lois-et-reglements-consolides/
On passe par l'extraction quotidienne JSON maintenue par la Fabrique numérique des
ministères sociaux (paquet npm ``@socialgouv/legi-data``), qui contient le Code du travail
(LEGITEXT000006072050) sous forme d'arbre sections → articles, avec les métadonnées LEGI
(identifiants LEGIARTI, état, dates de version, textes modificateurs).

Sous-ensemble retenu : Partie législative, Livre II « Le contrat de travail », Titres I à IV
(articles L121x à L124x), articles EN VIGUEUR uniquement → ~456 articles.
"""

from __future__ import annotations

import html
import io
import json
import re
import tarfile
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

CODE_TRAVAIL_ID = "LEGITEXT000006072050"
NPM_PACKAGE = "@socialgouv/legi-data"
NPM_VERSION = "2.581.0"  # extraction du 2026-11 ; figée pour la reproductibilité
ARTICLE_PATTERN = re.compile(r"^L12[1-4]")  # Livre II, Titres I à IV
MAX_CHUNK_WORDS = 300
CHUNK_OVERLAP_PARAS = 1


# --------------------------------------------------------------------------- téléchargement
def download_code_travail(raw_dir: Path, version: str = NPM_VERSION) -> Path:
    """Télécharge le tarball npm et n'en extrait que le JSON du Code du travail."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"{CODE_TRAVAIL_ID}.json"
    if out.exists():
        return out
    url = f"https://registry.npmjs.org/{NPM_PACKAGE}/-/legi-data-{version}.tgz"
    print(f"Téléchargement de {url} (~60 Mo)…")
    with urllib.request.urlopen(url, timeout=300) as resp:
        blob = resp.read()
    member_name = f"package/data/{CODE_TRAVAIL_ID}.json"
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        member = tar.getmember(member_name)
        if not member.isfile():
            raise RuntimeError("Archive inattendue")
        data = tar.extractfile(member).read()  # type: ignore[union-attr]
    out.write_bytes(data)
    (raw_dir / "SOURCE.txt").write_text(
        f"{url}\nmembre: {member_name}\ntéléchargé le {datetime.now(timezone.utc).isoformat()}\n",
        encoding="utf-8",
    )
    return out


# --------------------------------------------------------------------------- nettoyage
_REF_RE = re.compile(r"\b([LRD])\.?\s?(\d{3,4}(?:-\d+){1,3})\b")


def html_to_paragraphs(texte_html: str) -> list[str]:
    """Le champ texteHtml garde les alinéas (<p>) que le champ texte a aplatis."""
    parts = re.split(r"</p>|<br\s*/?>", texte_html or "")
    paras = []
    for p in parts:
        p = re.sub(r"<[^>]+>", " ", p)
        p = clean_text(html.unescape(p))
        if p:
            paras.append(p)
    return paras


def clean_text(s: str) -> str:
    s = s.replace("\xa0", " ").replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.,)])", r"\1", s)            # « L. 5123-2 . » → « L. 5123-2. »
    s = re.sub(r"(\w)' (?=\w)", r"\1'", s)         # « l' article » (artefact HTML) → « l'article »
    s = re.sub(r"\(\s+", "(", s)
    return s


def normalize_article_num(s: str) -> str:
    """« L. 1234-9 », « l1234-9 », « article L 1234-9 » → « L1234-9 »."""
    m = _REF_RE.search(s.upper().replace("ART.", ""))
    if not m:
        return s.strip().upper()
    return f"{m.group(1)}{m.group(2)}"


def extract_refs(text: str) -> list[str]:
    return sorted({f"{m.group(1)}{m.group(2)}" for m in _REF_RE.finditer(text)})


def _ms_to_date(ms: int | None) -> str | None:
    if not ms or ms > 32_000_000_000_000:  # 2999-01-01 = « pas de fin »
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).date().isoformat()


# --------------------------------------------------------------------------- articles
@dataclass
class Article:
    doc_id: str            # numéro d'article, ex. "L1234-9" (identifiant stable et lisible)
    legiarti: str          # identifiant LEGI de la version en vigueur
    cid: str               # identifiant LEGI « chronique » de l'article
    breadcrumb: list[str]
    titre: str
    chapitre: str
    paragraphs: list[str]
    text: str
    nota: str | None
    in_force_since: str | None   # date de début de la version en vigueur (AAAA-MM-JJ)
    last_modifying_text: str | None
    refs: list[str] = field(default_factory=list)
    url: str = ""


def _walk(node: dict, path: list[str]):
    if node["type"] == "article":
        yield node["data"], path
        return
    for child in node.get("children", []):
        title = child["data"].get("title") if child["type"] == "section" else None
        yield from _walk(child, path + ([clean_text(title)] if title else []))


def load_articles(raw_json: Path, pattern: re.Pattern = ARTICLE_PATTERN) -> list[Article]:
    tree = json.loads(raw_json.read_text(encoding="utf-8"))
    articles: list[Article] = []
    for a, path in _walk(tree, []):
        num = a.get("num") or ""
        if a.get("etat") != "VIGUEUR" or not pattern.match(num):
            continue
        paras = html_to_paragraphs(a.get("texteHtml") or "") or [clean_text(a.get("texte") or "")]
        text = "\n".join(paras)
        mods = [m for m in a.get("lienModifications") or [] if m.get("linkOrientation") == "cible"]
        mods.sort(key=lambda m: m.get("dateSignaTexte") or "")
        last_mod = clean_text(mods[-1]["textTitle"]) if mods else None
        titre = next((p for p in path if p.startswith("Titre")), "")
        chapitre = next((p for p in path if p.startswith("Chapitre")), "")
        articles.append(
            Article(
                doc_id=num,
                legiarti=a["id"],
                cid=a.get("cid", ""),
                breadcrumb=path,
                titre=titre,
                chapitre=chapitre,
                paragraphs=paras,
                text=text,
                nota=clean_text(a["nota"]) if a.get("nota") else None,
                in_force_since=_ms_to_date(a.get("dateDebut")),
                last_modifying_text=last_mod,
                refs=[r for r in extract_refs(text) if r != num],
                url=f"https://www.legifrance.gouv.fr/codes/article_lc/{a['id']}",
            )
        )
    # dédoublonnage défensif (un numéro = un article en vigueur)
    seen: dict[str, Article] = {}
    for art in articles:
        seen.setdefault(art.doc_id, art)
    return list(seen.values())


# --------------------------------------------------------------------------- chunking
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    part: int
    n_parts: int
    text: str            # texte indexé (avec l'en-tête de contexte)
    body: str            # texte brut de l'article (ou de la partie)
    titre: str
    chapitre: str
    breadcrumb: str
    in_force_since: str | None
    year: int | None
    url: str


def _header(art: Article) -> str:
    crumbs = [c for c in art.breadcrumb if not c.startswith(("Partie", "Première partie"))]
    return f"Code du travail, article {art.doc_id} — " + " > ".join(crumbs)


def chunk_article(art: Article, max_words: int = MAX_CHUNK_WORDS) -> list[Chunk]:
    """Un article = un chunk (unité juridique naturelle, médiane ~65 mots).
    Seuls les articles > max_words sont découpés par groupes d'alinéas, avec un alinéa de
    recouvrement, et chaque partie garde l'en-tête (numéro + fil d'Ariane) pour rester autoportante."""
    header = _header(art)
    groups: list[list[str]] = []
    if len(art.text.split()) <= max_words:
        groups = [art.paragraphs]
    else:
        cur: list[str] = []
        for p in art.paragraphs:
            if cur and len(" ".join(cur + [p]).split()) > max_words:
                groups.append(cur)
                cur = cur[-CHUNK_OVERLAP_PARAS:] if CHUNK_OVERLAP_PARAS else []
            cur.append(p)
        if cur:
            groups.append(cur)
    year = int(art.in_force_since[:4]) if art.in_force_since else None
    chunks = []
    for i, g in enumerate(groups):
        body = "\n".join(g)
        chunks.append(
            Chunk(
                chunk_id=f"{art.doc_id}#{i}",
                doc_id=art.doc_id,
                part=i,
                n_parts=len(groups),
                text=f"{header}\n{body}",
                body=body,
                titre=art.titre,
                chapitre=art.chapitre,
                breadcrumb=" > ".join(art.breadcrumb),
                in_force_since=art.in_force_since,
                year=year,
                url=art.url,
            )
        )
    return chunks


# --------------------------------------------------------------------------- I/O
def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
