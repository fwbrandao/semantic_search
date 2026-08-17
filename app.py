from __future__ import annotations

import html
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from embed.engine import CATEGORY_COLORS, SEED_ITEMS, SemanticSpace

ROOT = Path(__file__).resolve().parent
CSS = (ROOT / "assets" / "app.css").read_text(encoding="utf-8")

st.set_page_config(
    page_title="Semantic Search — Embeddings",
    page_icon="◈",
    layout="wide",
)

st.markdown(f"<style>{CSS}</style><div class='mesh'></div>", unsafe_allow_html=True)

EXAMPLES = [
    "queen",
    "a vehicle for driving",
    "quiet conversation in school",
    "capital city in europe",
    "something you eat",
]


@st.cache_resource(show_spinner=False)
def load_space(_pca_dims: int = 3) -> SemanticSpace:
    space = SemanticSpace()
    space.seed(SEED_ITEMS)
    return space


def hits_html(hits) -> str:
    if not hits:
        return "<div class='meta'>Add items, then search.</div>"
    rows = []
    for h in hits:
        width = max(4, min(100, int(h.similarity * 100)))
        rows.append(
            f"<div class='chip'>"
            f"<b>[{h.rank}]</b> {html.escape(h.text)} "
            f"<span class='meta'>({html.escape(h.category)} · sim {h.similarity})</span>"
            f"<div class='simbar'><span style='width:{width}%'></span></div>"
            f"</div>"
        )
    return "".join(rows)


def _axis_style(title: str) -> dict:
    return dict(
        title=title,
        gridcolor="rgba(231,226,255,0.12)",
        zerolinecolor="rgba(231,226,255,0.2)",
        backgroundcolor="rgba(13,11,33,0.15)",
        showbackground=True,
    )


def pca_figure(space: SemanticSpace, query: str = "", dims: int = 3) -> go.Figure:
    fig = go.Figure()
    by_cat: dict[str, list] = {}
    for item in space.items:
        by_cat.setdefault(item.category, []).append(item)

    use_3d = dims >= 3
    scatter = go.Scatter3d if use_3d else go.Scatter
    hover = (
        "<b>%{text}</b><br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<br>PC3=%{z:.3f}<extra></extra>"
        if use_3d
        else "<b>%{text}</b><br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<extra></extra>"
    )

    for category, items in by_cat.items():
        kwargs = dict(
            x=[i.xyz[0] for i in items],
            y=[i.xyz[1] for i in items],
            mode="markers+text",
            name=category,
            text=[i.text for i in items],
            textposition="top center",
            textfont=dict(color="#e7e2ff", size=11),
            marker=dict(
                size=7 if use_3d else 12,
                color=CATEGORY_COLORS.get(category, "#e7e2ff"),
                line=dict(width=1, color="rgba(255,255,255,0.35)"),
            ),
            hovertemplate=hover,
        )
        if use_3d:
            kwargs["z"] = [i.xyz[2] for i in items]
        fig.add_trace(scatter(**kwargs))

    q = query.strip()
    if q:
        xyz = space.project(q)
        if xyz is not None:
            qkwargs = dict(
                x=[xyz[0]],
                y=[xyz[1]],
                mode="markers+text",
                name="query",
                text=[q],
                textposition="bottom center",
                textfont=dict(color="#ffffff", size=12),
                marker=dict(
                    size=10 if use_3d else 16,
                    symbol="diamond" if use_3d else "star",
                    color="#ffffff",
                    line=dict(width=1.5, color="#00f5f5"),
                ),
                hovertemplate="<b>query</b><br>%{text}<extra></extra>",
            )
            if use_3d:
                qkwargs["z"] = [xyz[2]]
            fig.add_trace(scatter(**qkwargs))

    layout = dict(
        title=dict(
            text="PCA of embeddings — 3D" if use_3d else "PCA of embeddings — 2D",
            font=dict(color="#e7e2ff", size=16),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,11,33,0.35)",
        font=dict(color="#aca8c5"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=40, r=20, t=70, b=40),
        height=640,
    )
    if use_3d:
        layout["scene"] = dict(
            xaxis=_axis_style("Principal Component 1"),
            yaxis=_axis_style("Principal Component 2"),
            zaxis=_axis_style("Principal Component 3"),
            bgcolor="rgba(13,11,33,0.35)",
            camera=dict(eye=dict(x=1.55, y=1.35, z=1.15)),
        )
    else:
        layout["xaxis"] = dict(
            title="Principal Component 1",
            gridcolor="rgba(231,226,255,0.12)",
            zerolinecolor="rgba(231,226,255,0.2)",
        )
        layout["yaxis"] = dict(
            title="Principal Component 2",
            gridcolor="rgba(231,226,255,0.12)",
            zerolinecolor="rgba(231,226,255,0.2)",
            scaleanchor="x",
            scaleratio=1,
        )
    fig.update_layout(**layout)
    return fig


st.markdown(
    """
<div class="hud-wrap">
  <div class="hud-kicker">Information retrieval · local MiniLM</div>
  <h1 class="hud-title">Semantic Search</h1>
  <p class="hud-sub">
    Same embedding model for every string. Add words or sentences, watch 2D or
    3D PCA pull neighbors together, then rank the space by cosine similarity.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

with st.spinner("Warming local MiniLM embeddings…"):
    try:
        space = load_space(3)
        ready = True
        err = ""
    except Exception as e:
        ready = False
        err = f"{type(e).__name__}: {e}"

if not ready:
    st.error("Could not load the local embedder (Chroma MiniLM).\n\n" + err)
    st.stop()

if "extra_items" not in st.session_state:
    st.session_state.extra_items = []

for text, category in st.session_state.extra_items:
    space.add(text, category)

left, right = st.columns([1.05, 1.55], gap="large")

with left:
    example = st.selectbox("Example queries", ["— pick an example —"] + EXAMPLES)
    query = st.text_input(
        "Search query",
        value=example if example and not example.startswith("—") else "",
        placeholder="quiet conversation in school",
    )
    top_k = st.slider("top_k", 1, 10, 5)
    run = st.button("Search the space", type="primary")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    new_text = st.text_input("Word / sentence to add", placeholder="automobile")
    add = st.button("Add word or sentence")
    if add:
        cleaned = new_text.strip()
        if not cleaned:
            st.warning("Type a word or sentence first.")
        else:
            space.add(cleaned, "custom")
            if (cleaned, "custom") not in st.session_state.extra_items:
                st.session_state.extra_items.append((cleaned, "custom"))
            st.rerun()

    if run:
        q = query.strip()
        if not q:
            st.warning("Type a query first.")
        else:
            st.session_state["last_hits"] = space.search(q, top_k=top_k)
            st.session_state["last_query"] = q

    hits = st.session_state.get("last_hits", [])
    ratios = space.explained_variance()
    variance_label = " / ".join(f"PC{i} {r:.0%}" for i, r in enumerate(ratios, start=1))
    st.markdown(
        f"""
<div class="glass edition g" style="margin-top:1rem">
  <div class="edition-label">Nearest neighbors</div>
  <div class="meta">{len(space.items)} vectors · {html.escape(variance_label)}</div>
  {hits_html(hits)}
</div>
""",
        unsafe_allow_html=True,
    )

with right:
    view = st.radio("Map dimensions", ["3D", "2D"], horizontal=True, index=0)
    dims = 3 if view == "3D" else 2
    st.markdown(
        "<div class='glass edition w'><div class='edition-label'>Embedding map</div>"
        "<div class='meta'>PCA of the same MiniLM vectors used for search. "
        "Drag the 3D view to rotate.</div></div>",
        unsafe_allow_html=True,
    )
    fig = pca_figure(space, st.session_state.get("last_query", query), dims=dims)
    st.plotly_chart(fig, use_container_width=True)
