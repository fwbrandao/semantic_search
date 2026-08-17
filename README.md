# Semantic Search — Embeddings

Interactive map of word and sentence embeddings. Each string is encoded with
the same local MiniLM model used in RAG Face-Off, then shown two ways:

1. **Semantic search** — rank the corpus by cosine similarity.
2. **PCA map** — drop the same vectors into 2D or 3D so neighbors land near each other.

**Runs completely free.** No API key. Chroma ships MiniLM via ONNX (~80MB on first use).

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Add a word or sentence, then search. Nearby points
on the plot should also rank high in the neighbor list (`car` / `automobile`,
the two quiet-classroom sentences, and so on).

---

## How it works

The app is a short pipeline: **text → vector → rank + project**. Search uses
the full MiniLM vector. The plot is only a compressed view of those same vectors.

```
seed / add / query
        │
        ▼
   MiniLM embed   ← same model for every string
        │
        ├──────────────► cosine rank  → neighbor chips
        │
        └──────────────► PCA (PC1–PC3) → 2D / 3D map
```

Mental model: **MiniLM decides meaning, cosine decides rank, PCA is only the camera.**

### Layout of the repo

| Path | Role |
|---|---|
| `app.py` | Streamlit UI: inputs, neighbor list, Plotly map |
| `embed/engine.py` | All math: embed, store items, search, PCA |
| `assets/app.css` | RAG Face-Off look (mesh, glass, cyan/magenta) |
| `.streamlit/config.toml` | Dark theme so Streamlit widgets match |
| `requirements.txt` | Streamlit, Chroma (MiniLM), sklearn, Plotly |

There is no database and no API key. The “index” is an in-memory list of `Item`s.

### Step 0 — Boot the space

On first page load, `load_space()` builds one `SemanticSpace` and caches it
(`@st.cache_resource`), so MiniLM is not reloaded on every click.

`SemanticSpace.__post_init__` loads Chroma’s **DefaultEmbeddingFunction**: a
local ONNX MiniLM (same free embedder as RAG Face-Off).

Then `seed(SEED_ITEMS)` runs: 21 words/sentences with labels like `royalty`,
`vehicles`, `sentences`. Those labels are only for **color** on the map. They
do not affect search.

### Step 1 — Embed

`embed(texts)` sends strings through MiniLM and returns a matrix of floats.

Each string becomes one high-dimensional vector (hundreds of numbers). Meaning
is geometry: similar phrases land in similar directions.

- `seed` embeds the whole starter list in one batch.
- `add` embeds one new string.
- `search` and `project` embed the query the same way.

Same model, same space. That is the whole trick.

### Step 2 — Store an `Item`

An `Item` is:

- `text` — what you typed
- `category` — color bucket
- `vector` — the real MiniLM embedding (used for search)
- `xyz` — 3 PCA coordinates (used only for the plot)

`add` skips blanks and case-insensitive duplicates, appends the item, then
**refits PCA** so the map includes the new point.

The UI also keeps `st.session_state.extra_items` so words you add survive a
Streamlit rerun.

### Step 3 — Search (the actual retrieval)

`search(query, top_k)` is classic dense retrieval:

1. Embed the query → `qv`
2. Stack all item vectors → `X`
3. Cosine similarity: `(X @ qv) / (|X| |qv|)`
4. Sort high to low, keep `top_k`

Cosine is “how aligned are these two directions?” `1.0` is identical (or the
query itself if it is already in the list). That is why `automobile` scores
`1.0` against itself and `car` about `0.86`.

**Ranking uses the full MiniLM vector, not the 2D/3D PCA points.** The map can
lie a bit; the neighbor list is the honest ranking.

`app.py` only runs this when you click **Search the space**. Results go into
`last_hits` / `last_query` so they stay on screen.

### Step 4 — PCA (the map, not the search)

MiniLM space is too wide to draw. `refit()` asks sklearn for up to 3 principal
components:

1. Stack vectors into `X`
2. `PCA(n_components=3)` finds the 3 axes that keep the most variance
3. Each item gets `xyz = (PC1, PC2, PC3)`

`explained_variance()` is the “PC1 15% / PC2 10% / PC3 10%” line. Those three
axes only keep a slice of the original geometry. Neighbors can look closer or
farther on the plot than cosine says.

`project(query)` embeds the query, then **transforms** it with the **already
fitted** PCA (it does not refit). That is how the query marker appears in the
same coordinate system without moving the other points.

### Step 5 — Draw the UI

`app.py` is one Streamlit script (it reruns top to bottom on every interaction).

**Left column**

- Example dropdown + query box + `top_k`
- Add-word box
- Glass “Nearest neighbors” panel — `hits_html` turns each `Hit` into a chip
  and a similarity bar

**Right column**

- 3D / 2D radio
- `pca_figure` builds a Plotly scatter (or `Scatter3d`) colored by category
- If there is a last query, it is projected and drawn as a white marker

CSS in `assets/app.css` is the Face-Off HUD: dark mesh, gradient title, glass
cards, pill buttons.

### What happens when you click each control

| You do | What runs |
|---|---|
| Open the page | Load MiniLM → embed 21 seeds → fit PCA → draw empty neighbors + map |
| **Add word or sentence** | Embed new text → append `Item` → refit PCA → rerun page |
| **Search the space** | Embed query → cosine vs all items → store top-k → draw chips + project query onto the map |
| Switch **3D / 2D** | Same `xyz`; Plotly just hides the Z axis in 2D |
