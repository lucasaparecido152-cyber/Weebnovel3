"""
Tradutor de Web Novels com Glossário
------------------------------------
Instalação:
    pip install streamlit deep-translator pandas

Execução:
    streamlit run app.py
"""

import json
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from deep_translator import GoogleTranslator

GLOSSARY_FILE = Path("glossario.json")
MAX_CHARS = 4000  # limite do Google é 5000; deixamos uma folga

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


# ---------------------------------------------------------------------------
# Glossário (persistência)
# ---------------------------------------------------------------------------
def load_glossary() -> dict:
    if GLOSSARY_FILE.exists():
        try:
            data = json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))
            return {
                "pre": data.get("pre", []),
                "post": data.get("post", []),
            }
        except Exception:
            pass
    return {"pre": [], "post": []}


def save_glossary(pre_df: pd.DataFrame, post_df: pd.DataFrame) -> None:
    def clean(df, a, b):
        rows = []
        for _, r in df.iterrows():
            x, y = str(r.get(a, "") or "").strip(), str(r.get(b, "") or "").strip()
            if x and y:
                rows.append({a: x, b: y})
        return rows

    data = {
        "pre": clean(pre_df, "Original", "Tradução"),
        "post": clean(post_df, "Errado", "Correto"),
    }
    GLOSSARY_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Lógica de tradução
# ---------------------------------------------------------------------------
def protect_terms(text: str, pre_terms: list, case_sensitive: bool):
    """
    Troca os termos do glossário por marcadores (ex.: ZQX0XQZ) ANTES de enviar
    ao Google, para que nomes e termos não sejam traduzidos/alterados.
    Retorna o texto com marcadores e o mapa {id: tradução_final}.
    """
    mapping = {}
    flags = 0 if case_sensitive else re.IGNORECASE
    # Termos maiores primeiro, para evitar que "Fire" capture "Fire Dragon"
    ordered = sorted(pre_terms, key=lambda t: len(t["Original"]), reverse=True)

    for i, term in enumerate(ordered):
        pattern = re.compile(re.escape(term["Original"]), flags)
        if pattern.search(text):
            token = f"ZQX{i}XQZ"
            text = pattern.sub(token, text)
            mapping[i] = term["Tradução"]
    return text, mapping


def restore_terms(text: str, mapping: dict) -> str:
    """Substitui os marcadores pela tradução definida no glossário."""
    for i, final in mapping.items():
        # tolera espaços/maiúsculas que o Google possa ter inserido no marcador
        pattern = re.compile(
            r"Z\s*Q\s*X\s*" + str(i) + r"\s*X\s*Q\s*Z", re.IGNORECASE
        )
        text = pattern.sub(lambda _m, f=final: f, text)
    return text


def apply_post_corrections(text: str, post_terms: list, case_sensitive: bool) -> str:
    """Corrige palavras que o Google traduziu de forma indesejada."""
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


def split_into_chunks(text: str, max_chars: int = MAX_CHARS) -> list:
    """Divide o texto em blocos respeitando as quebras de linha."""
    chunks, current, size = [], [], 0

    def flush():
        nonlocal current, size
        if current:
            chunks.append("\n".join(current))
            current, size = [], 0

    for line in text.split("\n"):
        # linha gigante: quebra por frases
        if len(line) > max_chars:
            flush()
            parts = re.split(r"(?<=[.!?。！？])\s*", line)
            buf = ""
            for p in parts:
                if len(buf) + len(p) + 1 > max_chars:
                    if buf:
                        chunks.append(buf)
                    buf = p
                else:
                    buf = f"{buf} {p}".strip()
            if buf:
                chunks.append(buf)
            continue

        if size + len(line) + 1 > max_chars:
            flush()
        current.append(line)
        size += len(line) + 1
    flush()
    return chunks


def translate_chunk(translator: GoogleTranslator, chunk: str, retries: int = 3) -> str:
    if not chunk.strip():
        return chunk
    for attempt in range(retries):
        try:
            return translator.translate(chunk) or ""
        except Exception as e:
            if attempt == retries - 1:
                raise e
            time.sleep(1.5 * (attempt + 1))
    return chunk


def translate_text(text, source, target, pre_terms, post_terms, case_sensitive, progress=None):
    translator = GoogleTranslator(source=source, target=target)

    protected, mapping = protect_terms(text, pre_terms, case_sensitive)
    chunks = split_into_chunks(protected)

    results = []
    for idx, chunk in enumerate(chunks, start=1):
        results.append(translate_chunk(translator, chunk))
        if progress:
            progress(idx / len(chunks))
        time.sleep(0.3)  # evita bloqueio por excesso de requisições

    translated = "\n".join(results)
    translated = restore_terms(translated, mapping)
    translated = apply_post_corrections(translated, post_terms, case_sensitive)
    return translated


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Tradutor de Web Novels", page_icon="📖", layout="wide")
st.title("📖 Tradutor de Web Novels")
st.caption("Google Tradutor + glossário de nomes e termos")

if "glossary" not in st.session_state:
    st.session_state.glossary = load_glossary()

with st.sidebar:
    st.header("⚙️ Configurações")
    src_name = st.selectbox("Idioma de origem", list(LANGUAGES), index=0)
    tgt_name = st.selectbox(
        "Idioma de destino",
        [k for k in LANGUAGES if k != "Detectar automaticamente"],
        index=8,  # Português
    )
    case_sensitive = st.checkbox(
        "Glossário diferencia maiúsculas/minúsculas", value=False
    )
    st.divider()
    st.markdown(
        "**Como funciona o glossário**\n\n"
        "- **Antes da tradução:** o termo original é trocado por um marcador "
        "e, no final, pela tradução que você definiu (ideal para nomes).\n"
        "- **Depois da tradução:** corrige palavras que o Google traduziu "
        "de forma errada."
    )

tab_trad, tab_gloss = st.tabs(["🌐 Tradução", "📚 Glossário"])

# ----------------------------- Aba Glossário -------------------------------
with tab_gloss:
    st.subheader("1) Termos protegidos (antes da tradução)")
    st.caption("Ex.: `Lin Feng` → `Lin Feng` | `Azure Dragon Sect` → `Seita do Dragão Azul`")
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
                "pre": pre_df.dropna().to_dict("records"),
                "post": post_df.dropna().to_dict("records"),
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
    mode = st.radio("Entrada", ["Colar texto", "Enviar arquivo .txt"], horizontal=True)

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
        # usa o que está nas tabelas agora (mesmo sem salvar)
        pre_terms = [
            {"Original": str(r["Original"]).strip(), "Tradução": str(r["Tradução"]).strip()}
            for _, r in pre_df.iterrows()
            if str(r["Original"]).strip() not in ("", "None", "nan")
            and str(r["Tradução"]).strip() not in ("", "None", "nan")
        ]
        post_terms = [
            {"Errado": str(r["Errado"]).strip(), "Correto": str(r["Correto"]).strip()}
            for _, r in post_df.iterrows()
            if str(r["Errado"]).strip() not in ("", "None", "nan")
            and str(r["Correto"]).strip() not in ("", "None", "nan")
        ]

        bar = st.progress(0.0, text="Traduzindo...")
        try:
            result = translate_text(
                text,
                LANGUAGES[src_name],
                LANGUAGES[tgt_name],
                pre_terms,
                post_terms,
                case_sensitive,
                progress=lambda p: bar.progress(p, text=f"Traduzindo... {int(p * 100)}%"),
            )
            bar.empty()
            st.session_state.result = result
        except Exception as e:
            bar.empty()
            st.error(f"Erro na tradução: {e}")

    if st.session_state.get("result"):
        st.subheader("Resultado")
        st.text_area("Texto traduzido", st.session_state.result, height=400)
        st.download_button(
            "⬇️ Baixar tradução (.txt)",
            data=st.session_state.result,
            file_name="traducao.txt",
            mime="text/plain",
        )
