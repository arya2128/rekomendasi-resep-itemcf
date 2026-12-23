"""
Sistem Rekomendasi Resep Masakan Menggunakan Item-Based Collaborative Filtering
Aplikasi Streamlit — Universitas AMIKOM Yogyakarta, mata kuliah Sistem Rekomendasi (SI155)
"""
import os

import altair as alt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

DATA_DIR = os.path.join(os.path.dirname(__file__), "data_app")

st.set_page_config(page_title="Rekomendasi Resep Masakan", page_icon="🍳", layout="wide")


# ---------------------------------------------------------------- data & model
@st.cache_data
def load_data():
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings_filtered.csv"), parse_dates=["date"])
    recipes = pd.read_csv(os.path.join(DATA_DIR, "recipes_filtered.csv"))
    recipes["judul"] = recipes["name"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip().str.title()
    return ratings, recipes


@st.cache_resource
def build_model(ratings):
    # pembagian data latih/uji: 80% interaksi awal tiap pengguna (urut tanggal) = data latih
    data = ratings.sort_values(["user_id", "date", "recipe_id"]).reset_index(drop=True)
    urutan = data.groupby("user_id").cumcount()
    jumlah = data.groupby("user_id")["recipe_id"].transform("size")
    is_train = urutan < np.ceil(0.8 * jumlah)
    train, test = data[is_train], data[~is_train]
    test = test[test.recipe_id.isin(train.recipe_id)]

    user_ids = np.sort(train.user_id.unique())
    item_ids = np.sort(train.recipe_id.unique())
    u_idx = {u: i for i, u in enumerate(user_ids)}
    i_idx = {r: j for j, r in enumerate(item_ids)}

    R = sp.csr_matrix(
        (train.rating.astype(float).to_numpy(),
         (train.user_id.map(u_idx).to_numpy(), train.recipe_id.map(i_idx).to_numpy())),
        shape=(len(user_ids), len(item_ids)),
    )
    user_mean = np.asarray(R.sum(axis=1)).ravel() / np.diff(R.indptr)

    # adjusted cosine similarity
    Rc = R.copy()
    Rc.data -= np.repeat(user_mean, np.diff(R.indptr))
    num = (Rc.T @ Rc).toarray()
    norm = np.sqrt(np.asarray(Rc.multiply(Rc).sum(axis=0)).ravel())
    den = np.outer(norm, norm)
    S = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    np.fill_diagonal(S, 0)

    return dict(train=train, test=test, user_ids=user_ids, item_ids=item_ids,
                u_idx=u_idx, i_idx=i_idx, R=R, user_mean=user_mean, S=S)


def predict_all(m, u, k):
    """Prediksi weighted sum untuk semua resep bagi pengguna indeks u.
    Mengembalikan (prediksi, total similarity tetangga) untuk tiap resep."""
    R, S = m["R"], m["S"]
    rated = R.indices[R.indptr[u]:R.indptr[u + 1]]
    ratings = R.data[R.indptr[u]:R.indptr[u + 1]]
    sims = S[:, rated].copy()                     # (jumlah resep × resep yang sudah dirating)
    sims[sims < 0] = 0                            # hanya tetangga dengan similarity positif
    if sims.shape[1] > k:                         # ambil k tetangga paling mirip
        cut = np.partition(sims, -k, axis=1)[:, -k][:, None]
        sims[sims < cut] = 0
    total = sims.sum(axis=1)
    pred = np.divide(sims @ ratings, total, out=np.full(len(total), np.nan), where=total > 0)
    return pred, total


def predict_one(m, u, j, k):
    R, S = m["R"], m["S"]
    rated = R.indices[R.indptr[u]:R.indptr[u + 1]]
    ratings = R.data[R.indptr[u]:R.indptr[u + 1]]
    sims = S[j, rated]
    pos = sims > 0
    if not pos.any():
        return m["user_mean"][u]
    sims, ratings = sims[pos], ratings[pos]
    if len(sims) > k:
        top = np.argpartition(-sims, k)[:k]
        sims, ratings = sims[top], ratings[top]
    return float(sims @ ratings / sims.sum())


@st.cache_data
def evaluasi(_m):
    path = os.path.join(DATA_DIR, "evaluasi.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    m = _m
    tu = m["test"].user_id.map(m["u_idx"]).to_numpy()
    ti = m["test"].recipe_id.map(m["i_idx"]).to_numpy()
    actual = m["test"].rating.to_numpy(dtype=float)
    rows = []
    for k in [5, 10, 20, 30, 50]:
        pred = np.array([predict_one(m, u, j, k) for u, j in zip(tu, ti)])
        rows.append({"k": str(k), "MAE": np.mean(np.abs(actual - pred)),
                     "RMSE": np.sqrt(np.mean((actual - pred) ** 2))})
    base = m["user_mean"][tu]
    rows.append({"k": "baseline (rata-rata pengguna)", "MAE": np.mean(np.abs(actual - base)),
                 "RMSE": np.sqrt(np.mean((actual - base) ** 2))})
    return pd.DataFrame(rows)


ratings, recipes = load_data()
m = build_model(ratings)
judul = recipes.set_index("id")["judul"]
tags = recipes.set_index("id")["tags"]


def label_resep(rid):
    return judul.get(rid, str(rid))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    k = st.slider("k (jumlah resep tetangga)", 5, 50, 20, step=5,
                  help="Banyaknya resep paling mirip yang dipakai untuk memprediksi rating.")
    n = st.slider("Top-N (jumlah rekomendasi)", 5, 20, 10)
    st.divider()
    st.caption("**Kelompok**")
    st.caption("Arya Robby Adhyaksa (24.12.3275)  \nSherly Meisya Maharani (24.12.3301)  \nDini Evri Rahmalia")
    st.caption("Dosen pengampu: Afrig Aminuddin, S.Kom., M.Eng., Ph.D.")

# ---------------------------------------------------------------- header
st.caption("Universitas AMIKOM Yogyakarta • Sistem Rekomendasi (SI155)")
st.title("🍳 Sistem Rekomendasi Resep Masakan")
st.write("Menggunakan **Item-Based Collaborative Filtering** dengan **adjusted cosine similarity** "
         "pada dataset Food.com Recipes and Interactions.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rating", f"{len(ratings):,}".replace(",", "."))
c2.metric("Pengguna", f"{ratings.user_id.nunique():,}".replace(",", "."))
c3.metric("Resep", f"{ratings.recipe_id.nunique():,}".replace(",", "."))
c4.metric("Rata-rata rating", f"{ratings.rating.mean():.2f}".replace(".", ","))

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["👤 Rekomendasi Pengguna", "🔍 Resep Serupa", "✨ Pengguna Baru", "📊 Eksplorasi Data", "📏 Evaluasi"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Rekomendasi untuk pengguna yang sudah ada")
    jumlah_rating = np.diff(m["R"].indptr)
    opsi = sorted(m["user_ids"], key=lambda uid: -jumlah_rating[m["u_idx"][uid]])
    uid = st.selectbox("Pilih user_id", opsi,
                       format_func=lambda x: f"{x}  ({jumlah_rating[m['u_idx'][x]]} resep dirating)")
    u = m["u_idx"][uid]

    pred, total = predict_all(m, u, k)
    rated = set(m["R"].indices[m["R"].indptr[u]:m["R"].indptr[u + 1]])
    kandidat = [j for j in range(len(m["item_ids"])) if j not in rated and not np.isnan(pred[j])]
    # urutkan berdasarkan prediksi, lalu total similarity sebagai penentu jika prediksinya sama
    kandidat.sort(key=lambda j: (-round(pred[j], 6), -total[j]))
    top = kandidat[:n]

    st.markdown(f"**Top-{n} rekomendasi**")
    st.dataframe(pd.DataFrame({
        "Peringkat": range(1, len(top) + 1),
        "Resep": [label_resep(m["item_ids"][j]) for j in top],
        "Prediksi rating": [round(pred[j], 3) for j in top],
        "Total similarity": [round(total[j], 3) for j in top],
    }), hide_index=True, width="stretch")
    st.caption("Jika prediksi rating sama, resep dengan total similarity tetangga lebih besar ditempatkan lebih atas.")

    with st.expander("Riwayat: 10 resep yang paling disukai pengguna ini"):
        hist = m["train"][m["train"].user_id == uid].sort_values(["rating", "date"], ascending=[False, False]).head(10)
        st.dataframe(pd.DataFrame({"Resep": hist.recipe_id.map(label_resep), "Rating": hist.rating}),
                     hide_index=True, width="stretch")

    if top:
        with st.expander("Kenapa resep peringkat 1 direkomendasikan?"):
            j = top[0]
            rated_idx = m["R"].indices[m["R"].indptr[u]:m["R"].indptr[u + 1]]
            r_user = m["R"].data[m["R"].indptr[u]:m["R"].indptr[u + 1]]
            s = m["S"][j, rated_idx]
            order = np.argsort(-s)[:min(k, 5)]
            st.write(f"**{label_resep(m['item_ids'][j])}** mirip dengan resep yang sudah dinilai pengguna ini:")
            st.dataframe(pd.DataFrame({
                "Resep yang sudah dirating": [label_resep(m["item_ids"][rated_idx[o]]) for o in order],
                "Rating pengguna": r_user[order].astype(int),
                "Similarity": s[order].round(3),
            }), hide_index=True, width="stretch")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Cari resep yang mirip")
    pop = m["train"].recipe_id.value_counts()
    rid = st.selectbox("Pilih resep acuan", pop.index, format_func=label_resep)
    j = m["i_idx"][rid]
    mirip = np.argsort(-m["S"][j])[:n]
    st.caption(f"Resep acuan dirating oleh {pop[rid]} pengguna.")
    st.dataframe(pd.DataFrame({
        "Peringkat": range(1, n + 1),
        "Resep serupa": [label_resep(m["item_ids"][t]) for t in mirip],
        "Adjusted cosine": m["S"][j, mirip].round(3),
    }), hide_index=True, width="stretch")
    st.caption("Kemiripan dihitung dari pola rating pengguna, bukan dari bahan atau nama resep.")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.subheader("Rekomendasi untuk pengguna baru")
    st.write("Pilih beberapa resep yang kamu sukai. Sistem menjumlahkan kemiripan setiap resep lain "
             "dengan pilihanmu, lalu menampilkan yang skornya paling tinggi.")
    pilihan = st.multiselect("Resep favorit", pop.index, format_func=label_resep, max_selections=10)
    if pilihan:
        idx = [m["i_idx"][r] for r in pilihan]
        sims = m["S"][:, idx].copy()
        sims[sims < 0] = 0
        skor = sims.sum(axis=1)
        skor[idx] = -1
        top = np.argsort(-skor)[:n]
        top = [t for t in top if skor[t] > 0]
        if top:
            st.dataframe(pd.DataFrame({
                "Peringkat": range(1, len(top) + 1),
                "Resep": [label_resep(m["item_ids"][t]) for t in top],
                "Skor kemiripan": skor[top].round(3),
            }), hide_index=True, width="stretch")
        else:
            st.info("Belum ada resep yang mirip dengan pilihanmu.")
    else:
        st.info("Pilih minimal satu resep untuk melihat rekomendasi.")

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Eksplorasi data")
    n_u, n_i = ratings.user_id.nunique(), ratings.recipe_id.nunique()
    a, b, c = st.columns(3)
    a.metric("Sparsity", f"{1 - len(ratings) / (n_u * n_i):.2%}".replace(".", ","))
    b.metric("Data latih", f"{len(m['train']):,}".replace(",", "."))
    c.metric("Data uji", f"{len(m['test']):,}".replace(",", "."))

    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Distribusi rating**")
        st.bar_chart(ratings.rating.value_counts().sort_index())
    with kanan:
        st.markdown("**10 resep dengan rating terbanyak**")
        pop10 = ratings.recipe_id.value_counts().head(10)
        st.dataframe(pd.DataFrame({"Resep": pop10.index.map(label_resep), "Jumlah rating": pop10.values}),
                     hide_index=True, width="stretch")
    st.caption("Data berasal dari Food.com Recipes and Interactions (Majumder dkk., 2019). Rating 0 dibuang, "
               "lalu hanya pengguna dan resep dengan minimal 20 rating yang dipakai.")

# ---------------------------------------------------------------- tab 5
with tab5:
    st.subheader("Evaluasi model (MAE dan RMSE)")
    ev = evaluasi(m)
    st.dataframe(ev.round(4), hide_index=True, width="stretch")
    chart_df = ev.assign(k=ev["k"].astype(str).str.replace("baseline (rata-rata pengguna)", "baseline", regex=False))
    chart_df = chart_df.melt(id_vars="k", value_vars=["MAE", "RMSE"], var_name="Metrik", value_name="Nilai")
    st.altair_chart(
        alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("k:N", sort=None, title="k (jumlah tetangga)", axis=alt.Axis(labelAngle=0)),
            xOffset="Metrik:N",
            y=alt.Y("Nilai:Q", title="Nilai error"),
            color=alt.Color("Metrik:N", legend=alt.Legend(orient="top")),
            tooltip=["k", "Metrik", alt.Tooltip("Nilai:Q", format=".4f")],
        ).properties(height=320),
        width="stretch",
    )
    st.caption("Semakin kecil nilai MAE dan RMSE, semakin dekat prediksi dengan rating asli pada data uji. "
               "Baseline adalah tebakan rata-rata rating tiap pengguna.")
