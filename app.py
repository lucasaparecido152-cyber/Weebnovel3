"""
Tradutor de Web Novels com Glossário + Leitor de Site
-----------------------------------------------------
Instalação:
    pip install streamlit deep-translator pandas requests beautifulsoup4

Execução:
    streamlit run app.py
"""

import io
import json
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import quote, urljoin

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from deep_translator import GoogleTranslator
from deep_translator.exceptions import RequestError, TooManyRequests

GLOSSARY_FILE = Path("glossario.json")
MAX_CHARS = 4800     # limite do Google é 5000 caracteres
MAX_ENCODED = 6000   # limite do tamanho da URL (chinês/japonês ocupa ~9 chars cada)

LANGUAGES = {
    "Detectar automaticamente": "auto",
    "Inglês": "en",
    "Japonês": "ja",
    "Coreano": "ko",
    "Chinês (simplificado)": "zh-CN",
    "Chinês (tradicional)": "zh-TW",
    "Espanhol": "es",
    "Francês": "fr",
    "Alemão": "de",
    "Russo": "ru",
    "Português": "pt",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

NEXT_KEYWORDS = [
    "próximo", "proximo", "próx", "next", "siguiente", "suivant",
    "下一章", "下一页", "次へ", "次の", "다음", "›", "»", "→", ">>",
]


# ---------------------------------------------------------------------------
# Glossário (persistência)
# ---------------------------------------------------------------------------
def load_glossary() -> dict:
    if GLOSSARY_FILE.exists():
        try:
            data = json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))
            return {"pre": data.get("pre", []), "post": data.get("post", [])}
        except Exception:
            pass
    return {"pre": [], "post": []}


def valid_rows(df: pd.DataFrame, a: str, b: str) -> list:
    rows = []
    for _, r in df.iterrows():
        x = "" if pd.isna(r.get(a)) else str(r.get(a)).strip()
        y = "" if pd.isna(r.get(b)) else str(r.get(b)).strip()
        if x and y:
            rows.append({a: x, b: y})
    return rows


def save_glossary(pre_df: pd.DataFrame, post_df: pd.DataFrame) -> None:
    data = {
        "pre": valid_rows(pre_df, "Original", "Tradução"),
        "post": valid_rows(post_df, "Errado", "Correto"),
    }
    GLOSSARY_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Lógica de tradução
# ---------------------------------------------------------------------------
def protect_terms(text: str, pre_terms: list, case_sensitive: bool):
    """Troca termos do glossário por marcadores (ZQX0XQZ) antes de traduzir."""
    mapping = {}
    flags = 0 if case_sensitive else re.IGNORECASE
    ordered = sorted(pre_terms, key=lambda t: len(t["Original"]), reverse=True)

    for i, term in enumerate(ordered):
        pattern = re.compile(re.escape(term["Original"]), flags)
        if pattern.search(text):
            text = pattern.sub(f"ZQX{i}XQZ", text)
            mapping[i] = term["Tradução"]
    return text, mapping


def restore_terms(text: str, mapping: dict) -> str:
    for i, final in mapping.items():
        pattern = re.compile(r"Z\s*Q\s*X\s*" + str(i) + r"\s*X\s*Q\s*Z", re.IGNORECASE)
        text = pattern.sub(lambda _m, f=final: f, text)
    return text


def apply_post_corrections(text: str, post_terms: list, case_sensitive: bool) -> str:
    flags = 0 if case_sensitive else re.IGNORECASE
    ordered = sorted(post_terms, key=lambda t: len(t["Errado"]), reverse=True)
    for term in ordered:
        text = re.sub(
            re.escape(term["Errado"]),
            lambda _m, f=term["Correto"]: f,
            text,
            flags=flags,
        )
    return text


def split_into_chunks(text: str, max_chars: int = MAX_CHARS, max_encoded: int = MAX_ENCODED) -> list:
    """
    Divide o texto em blocos respeitando as quebras de linha.
    O Google Tradutor recebe o texto na URL, então o tamanho "codificado"
    também conta (importante para chinês, japonês e coreano).
    """
    def too_big(t: str) -> bool:
        return len(t) > max_chars or len(quote(t)) > max_encoded

    def hard_split(t: str) -> list:
        out = []
        while too_big(t):
            n = len(t)
            while n > 1 and too_big(t[:n]):
                n = max(1, int(n * 0.8))
            out.append(t[:n])
            t = t[n:]
        if t:
            out.append(t)
        return out

    chunks, current, chars, enc = [], [], 0, 0

    def flush():
        nonlocal current, chars, enc
        if current:
            chunks.append("\n".join(current))
        current, chars, enc = [], 0, 0

    for line in text.split("\n"):
        if too_big(line):
            flush()
            parts = re.split(r"(?<=[.!?。！？])\s*", line)
            buf = ""
            for p in parts:
                if too_big(buf + p):
                    if buf:
                        chunks.extend(hard_split(buf))
                    buf = p
                else:
                    buf += p
            if buf:
                chunks.extend(hard_split(buf))
            continue

        line_enc = len(quote(line)) + 3
        if chars + len(line) + 1 > max_chars or enc + line_enc > max_encoded:
            flush()
        current.append(line)
        chars += len(line) + 1
        enc += line_enc
    flush()
    return chunks


def translate_chunk(translator: GoogleTranslator, chunk: str, retries: int = 6) -> str:
    """
    Traduz um bloco.
    - 'too many requests': espera e tenta de novo.
    - erro de requisição/conexão: tenta de novo e, se persistir, divide o bloco ao meio.
    """
    if not chunk.strip():
        return chunk

    for attempt in range(retries):
        try:
            return translator.translate(chunk) or ""
        except TooManyRequests:
            if attempt == retries - 1:
                raise
            time.sleep(10 * (2 ** attempt))  # 10s, 20s, 40s, 80s, 160s
        except RequestError:
            # 1ª falha: pode ser instabilidade; tenta de novo uma vez
            if attempt == 0:
                time.sleep(3)
                continue
            # persiste: provavelmente o bloco está grande demais -> divide
            if len(chunk) > 200:
                lines = chunk.split("\n")
                if len(lines) > 1:
                    mid = len(lines) // 2
                    left, right = "\n".join(lines[:mid]), "\n".join(lines[mid:])
                else:
                    mid = len(chunk) // 2
                    left, right = chunk[:mid], chunk[mid:]
                return (
                    translate_chunk(translator, left, retries)
                    + ("\n" if len(lines) > 1 else "")
                    + translate_chunk(translator, right, retries)
                )
            if attempt == retries - 1:
                raise
            time.sleep(5 * attempt)
        except Exception as e:
            if "too many requests" in str(e).lower() and attempt < retries - 1:
                time.sleep(10 * (2 ** attempt))
                continue
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return chunk


def translate_text(text, source, target, pre_terms, post_terms, case_sensitive,
                   progress=None, chunk_delay=2.0):
    translator = GoogleTranslator(source=source, target=target)

    protected, mapping = protect_terms(text, pre_terms, case_sensitive)
    chunks = split_into_chunks(protected)

    results = []
    for idx, chunk in enumerate(chunks, start=1):
        results.append(translate_chunk(translator, chunk))
        if progress:
            progress(idx / len(chunks))
        time.sleep(chunk_delay)

    translated = "\n".join(results)
    translated = restore_terms(translated, mapping)
    return apply_post_corrections(translated, post_terms, case_sensitive)


# ---------------------------------------------------------------------------
# Leitura de site (scraping)
# ---------------------------------------------------------------------------
def fetch_soup(url: str) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding
    return BeautifulSoup(resp.text, "html.parser")


def extract_title(soup: BeautifulSoup) -> str:
    h = soup.find(["h1", "h2"])
    if h and h.get_text(strip=True):
        return h.get_text(" ", strip=True)
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    return "Capítulo"


def extract_content(soup: BeautifulSoup, selector: str = "") -> str:
    """Extrai o texto do capítulo. Com seletor CSS usa ele; senão tenta adivinhar."""
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "iframe"]):
        tag.decompose()

    node = None
    if selector.strip():
        node = soup.select_one(selector.strip())
        if node is None:
            raise ValueError(f"Seletor de conteúdo não encontrou nada: {selector}")
    else:
        best, best_score = None, 0
        for cand in soup.find_all(["div", "article", "section", "main"]):
            ps = cand.find_all("p", recursive=False)
            score = sum(len(p.get_text(strip=True)) for p in ps)
            if score > best_score:
                best, best_score = cand, score
        node = best or soup.body

    paragraphs = [p.get_text(" ", strip=True) for p in node.find_all("p")]
    paragraphs = [p for p in paragraphs if p]
    if paragraphs:
        return "\n\n".join(paragraphs)
    return re.sub(r"\n{3,}", "\n\n", node.get_text("\n", strip=True))


def find_next_url(soup: BeautifulSoup, current_url: str, selector: str = ""):
    """Procura o link do próximo capítulo."""
    def resolve(a):
        href = (a.get("href") or "").strip()
        if not href or href.startswith("#") or href.lower().startswith("javascript"):
            return None
        return urljoin(current_url, href)

    if selector.strip():
        a = soup.select_one(selector.strip())
        return resolve(a) if a else None

    # 1) rel="next"
    a = soup.find("a", rel=lambda r: r and "next" in r) or soup.find("link", rel="next")
    if a and resolve(a):
        return resolve(a)

    # 2) texto/atributos do link
    for a in soup.find_all("a", href=True):
        label = " ".join(
            [a.get_text(" ", strip=True), a.get("title", ""), a.get("id", ""),
             " ".join(a.get("class", []))]
        ).lower()
        if any(k in label for k in NEXT_KEYWORDS):
            url = resolve(a)
            if url:
                return url
    return None


def safe_name(text: str) -> str:
    return re.sub(r"[^\w\- ]+", "", text, flags=re.UNICODE).strip()[:50] or "capitulo"


def build_zip(chapters: list) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, ch in enumerate(chapters, start=1):
            zf.writestr(f"{i:03d}_{safe_name(ch['title'])}.txt", ch["text"])
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Tradutor de Web Novels", page_icon="📖", layout="wide")

# Impede o tradutor automático do navegador de alterar a página
# (causa do erro "removeChild" no Streamlit)
components.html(
    """<script>
    const d = window.parent.document;
    d.documentElement.setAttribute('translate', 'no');
    d.documentElement.classList.add('notranslate');
    if (!d.querySelector('meta[name="google"]')) {
        const m = d.createElement('meta');
        m.name = 'google'; m.content = 'notranslate';
        d.head.appendChild(m);
    }
    </script>""",
    height=0,
)
st.title("📖 Tradutor de Web Novels")
st.caption("Google Tradutor + glossário + leitura automática de capítulos")

if "glossary" not in st.session_state:
    st.session_state.glossary = load_glossary()
st.session_state.setdefault("chapters", [])
st.session_state.setdefault("next_url", "")

with st.sidebar:
    st.header("⚙️ Configurações")
    src_name = st.selectbox("Idioma de origem", list(LANGUAGES), index=0)
    tgt_name = st.selectbox(
        "Idioma de destino",
        [k for k in LANGUAGES if k != "Detectar automaticamente"],
        index=8,
    )
    case_sensitive = st.checkbox("Glossário diferencia maiúsculas/minúsculas", value=False)
    chunk_delay = st.number_input(
        "Pausa entre blocos do Google (seg)", 0.5, 30.0, 3.0, step=0.5,
        help="Aumente se aparecer o erro 'too many requests'.",
    )
    st.divider()
    st.markdown(
        "**Glossário**\n\n"
        "- **Antes da tradução:** protege nomes e termos.\n"
        "- **Depois da tradução:** corrige palavras traduzidas de forma errada."
    )

tab_trad, tab_gloss = st.tabs(["🌐 Tradução", "📚 Glossário"])

# ----------------------------- Aba Glossário -------------------------------
with tab_gloss:
    st.subheader("1) Termos protegidos (antes da tradução)")
    st.caption("Ex.: `Azure Dragon Sect` → `Seita do Dragão Azul`")
    pre_df = st.data_editor(
        pd.DataFrame(st.session_state.glossary["pre"], columns=["Original", "Tradução"]),
        num_rows="dynamic",
        use_container_width=True,
        key="pre_editor",
    )

    st.subheader("2) Correções (depois da tradução)")
    st.caption("Ex.: `Mestre da Seita` → `Líder da Seita`")
    post_df = st.data_editor(
        pd.DataFrame(st.session_state.glossary["post"], columns=["Errado", "Correto"]),
        num_rows="dynamic",
        use_container_width=True,
        key="post_editor",
    )

    c1, c2, c3 = st.columns(3)
    if c1.button("💾 Salvar glossário", type="primary"):
        save_glossary(pre_df, post_df)
        st.session_state.glossary = load_glossary()
        st.success("Glossário salvo em glossario.json")

    c2.download_button(
        "⬇️ Exportar (JSON)",
        data=json.dumps(
            {
                "pre": valid_rows(pre_df, "Original", "Tradução"),
                "post": valid_rows(post_df, "Errado", "Correto"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        file_name="glossario.json",
        mime="application/json",
    )

    uploaded_gloss = c3.file_uploader("Importar glossário (JSON)", type="json")
    if uploaded_gloss is not None:
        try:
            imported = json.load(uploaded_gloss)
            st.session_state.glossary = {
                "pre": imported.get("pre", []),
                "post": imported.get("post", []),
            }
            GLOSSARY_FILE.write_text(
                json.dumps(st.session_state.glossary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            st.success("Glossário importado! Recarregue a página para ver as tabelas.")
        except Exception as e:
            st.error(f"Arquivo inválido: {e}")

# ----------------------------- Aba Tradução --------------------------------
with tab_trad:
    pre_terms = valid_rows(pre_df, "Original", "Tradução")
    post_terms = valid_rows(post_df, "Errado", "Correto")
    source, target = LANGUAGES[src_name], LANGUAGES[tgt_name]

    mode = st.radio(
        "Entrada",
        ["Buscar de um site (URL)", "Colar texto", "Enviar arquivo .txt"],
        horizontal=True,
    )

    # ---------- Modo site: puxa o capítulo e segue para o próximo ----------
    if mode == "Buscar de um site (URL)":
        start_url = st.text_input(
            "URL do primeiro capítulo", placeholder="https://site-da-novel.com/capitulo-1"
        )

        col1, col2, col3 = st.columns(3)
        max_chapters = col1.number_input("Quantos capítulos?", 1, 200, 3)
        delay = col2.number_input("Pausa entre capítulos (seg)", 0.0, 30.0, 2.0, step=0.5)
        auto_follow = col3.checkbox("Seguir para o próximo capítulo", value=True)

        with st.expander("Seletores CSS (opcional, use se a detecção automática falhar)"):
            content_sel = st.text_input(
                "Seletor do texto do capítulo", placeholder="ex.: div.chapter-content"
            )
            next_sel = st.text_input(
                "Seletor do botão 'Próximo'", placeholder="ex.: a#next_chap"
            )
            st.caption(
                "Para achar o seletor: clique com o botão direito no texto → "
                "Inspecionar → botão direito no elemento → Copy → Copy selector."
            )

        def run(url: str, how_many: int):
            visited = {c["url"] for c in st.session_state.chapters}
            with st.status("Processando capítulos...", expanded=True) as status:
                for n in range(how_many):
                    if not url:
                        st.write("⛔ Não encontrei link para o próximo capítulo.")
                        st.session_state.next_url = ""
                        break
                    if url in visited:
                        st.write("⛔ Esse capítulo já foi processado. Parando.")
                        break
                    try:
                        st.write(f"📥 Baixando: {url}")
                        soup = fetch_soup(url)
                        title = extract_title(soup)
                        content = extract_content(
                            BeautifulSoup(str(soup), "html.parser"), content_sel
                        )
                        next_url = find_next_url(soup, url, next_sel) if auto_follow else None

                        if len(content) < 200:
                            st.write("⚠️ Texto muito curto; confira o seletor do conteúdo.")

                        st.write(f"🌐 Traduzindo: {title}")
                        translated = translate_text(
                            f"{title}\n\n{content}",
                            source, target, pre_terms, post_terms, case_sensitive,
                            chunk_delay=chunk_delay,
                        )
                    except Exception as e:
                        st.error(f"Erro em {url}: {e}")
                        break

                    st.session_state.chapters.append(
                        {"url": url, "title": title, "text": translated}
                    )
                    visited.add(url)
                    st.session_state.next_url = next_url or ""
                    url = next_url
                    time.sleep(delay)
                status.update(label="Concluído", state="complete")

        b1, b2 = st.columns(2)
        if b1.button("🚀 Buscar e traduzir", type="primary", disabled=not start_url.strip()):
            st.session_state.chapters = []
            run(start_url.strip(), int(max_chapters))

        if b2.button(
            "➡️ Continuar do próximo capítulo",
            disabled=not st.session_state.next_url,
            help=st.session_state.next_url or "Nenhum próximo capítulo disponível ainda.",
        ):
            run(st.session_state.next_url, int(max_chapters))

        if st.session_state.chapters:
            chapters = st.session_state.chapters
            st.subheader(f"Capítulos traduzidos ({len(chapters)})")

            d1, d2 = st.columns(2)
            d1.download_button(
                "⬇️ Baixar tudo em um .txt",
                data="\n\n" + ("\n\n" + "=" * 40 + "\n\n").join(c["text"] for c in chapters),
                file_name="traducao_completa.txt",
                mime="text/plain",
            )
            d2.download_button(
                "⬇️ Baixar um .txt por capítulo (.zip)",
                data=build_zip(chapters),
                file_name="capitulos.zip",
                mime="application/zip",
            )

            for i, ch in enumerate(chapters, start=1):
                with st.expander(f"{i}. {ch['title']}"):
                    st.caption(ch["url"])
                    st.text_area(
                        "Texto traduzido", ch["text"], height=300, key=f"ch_{i}_{len(chapters)}"
                    )

    # ---------- Modos manuais (colar / arquivo) ----------
    else:
        text = ""
        if mode == "Colar texto":
            text = st.text_area("Texto do capítulo", height=300)
        else:
            f = st.file_uploader("Arquivo .txt", type="txt")
            if f:
                raw = f.read()
                for enc in ("utf-8", "utf-8-sig", "latin-1"):
                    try:
                        text = raw.decode(enc)
                        break
                    except UnicodeDecodeError:
                        continue
                st.text_area("Pré-visualização", text[:3000], height=150, disabled=True)

        if st.button("🚀 Traduzir", type="primary", disabled=not text.strip()):
            bar = st.progress(0.0, text="Traduzindo...")
            try:
                st.session_state.result = translate_text(
                    text, source, target, pre_terms, post_terms, case_sensitive,
                    chunk_delay=chunk_delay,
                    progress=lambda p: bar.progress(p, text=f"Traduzindo... {int(p * 100)}%"),
                )
            except Exception as e:
                st.error(f"Erro na tradução: {e}")
            bar.empty()

        if st.session_state.get("result"):
            st.subheader("Resultado")
            st.text_area("Texto traduzido", st.session_state.result, height=400)
            st.download_button(
                "⬇️ Baixar tradução (.txt)",
                data=st.session_state.result,
                file_name="traducao.txt",
                mime="text/plain",
            )
