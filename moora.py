"""SPK Kelayakan Pemberian Pinjaman (Jaminan BPKB) - Fuzzy Tsukamoto
Jalankan:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SPK Kelayakan Pinjaman – Fuzzy Tsukamoto", page_icon="💳", layout="wide")

# ----------------------------------------------------------------------------
# 1. Inti metode Fuzzy Tsukamoto
# ----------------------------------------------------------------------------
def turun(x, lo, hi):
    """Representasi linear turun (himpunan RENDAH)."""
    if x <= lo:
        return 1.0
    if x >= hi:
        return 0.0
    return (hi - x) / (hi - lo)


def naik(x, lo, hi):
    """Representasi linear naik (himpunan TINGGI)."""
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    return (x - lo) / (hi - lo)


def fuzzifikasi(x, lo, hi):
    return {"Rendah": turun(x, lo, hi), "Tinggi": naik(x, lo, hi)}


# Basis aturan: (Penghasilan, Pinjaman, Jaminan) -> Keputusan
RULES = [
    ("Tinggi", "Rendah", "Tinggi", "Layak"),
    ("Tinggi", "Rendah", "Rendah", "Layak"),
    ("Tinggi", "Tinggi", "Tinggi", "Layak"),
    ("Tinggi", "Tinggi", "Rendah", "Tidak Layak"),
    ("Rendah", "Rendah", "Tinggi", "Layak"),
    ("Rendah", "Rendah", "Rendah", "Tidak Layak"),
    ("Rendah", "Tinggi", "Tinggi", "Tidak Layak"),
    ("Rendah", "Tinggi", "Rendah", "Tidak Layak"),
]


def z_dari_alpha(alpha, konsekuen, zmin, zmax):
    """Invers fungsi keanggotaan output yang monoton."""
    if konsekuen == "Layak":          # monoton naik
        return zmin + alpha * (zmax - zmin)
    return zmax - alpha * (zmax - zmin)  # Tidak Layak: monoton turun


def inferensi(p, j, k, cfg):
    mp = fuzzifikasi(p, *cfg["penghasilan"])
    mj = fuzzifikasi(j, *cfg["pinjaman"])
    mk = fuzzifikasi(k, *cfg["jaminan"])
    zmin, zmax = cfg["z"]
    baris = []
    for i, (a, b, c, out) in enumerate(RULES, 1):
        alpha = min(mp[a], mj[b], mk[c])            # operator AND = min
        z = z_dari_alpha(alpha, out, zmin, zmax)
        baris.append({"Aturan": f"R{i}", "Penghasilan": a, "Pinjaman": b, "Jaminan": c,
                      "Then": out, "α (fire strength)": alpha, "z": z, "α·z": alpha * z})
    tbl = pd.DataFrame(baris)
    total_a = tbl["α (fire strength)"].sum()
    z_akhir = tbl["α·z"].sum() / total_a if total_a > 0 else 0.0   # rata-rata terbobot
    return mp, mj, mk, tbl, z_akhir


def keputusan(z, ambang):
    return "DITERIMA (Layak)" if z >= ambang else "DITOLAK (Tidak Layak)"


def rp(v):
    return "Rp " + f"{v:,.0f}".replace(",", ".")


# ----------------------------------------------------------------------------
# 2. Sidebar: parameter model
# ----------------------------------------------------------------------------
st.sidebar.header("⚙️ Parameter Himpunan Fuzzy")
st.sidebar.caption("Batas bawah = keanggotaan 'Rendah' penuh; batas atas = 'Tinggi' penuh.")


def rentang(label, lo, hi, step):
    c1, c2 = st.sidebar.columns(2)
    a = c1.number_input(f"{label} min", value=lo, step=step, min_value=0)
    b = c2.number_input(f"{label} max", value=hi, step=step, min_value=0)
    return a, b


cfg = {
    "penghasilan": rentang("Penghasilan", 2_000_000, 10_000_000, 500_000),
    "pinjaman": rentang("Pinjaman", 5_000_000, 50_000_000, 1_000_000),
    "jaminan": rentang("Jaminan", 20_000_000, 150_000_000, 5_000_000),
    "z": (0, 100),
}
ambang = st.sidebar.slider("Ambang keputusan (skor z ≥ ambang → diterima)", 0, 100, 50)

for nama, (lo, hi) in list(cfg.items())[:3]:
    if lo >= hi:
        st.sidebar.error(f"Batas {nama}: min harus < max.")
        st.stop()

# ----------------------------------------------------------------------------
# 3. Halaman utama
# ----------------------------------------------------------------------------
st.title("💳 SPK Kelayakan Pemberian Pinjaman")
st.caption("Studi kasus: perusahaan pembiayaan dengan jaminan BPKB · Metode: Fuzzy Inference System Tsukamoto")

tab1, tab2, tab3 = st.tabs(["🧮 Simulasi Satu Nasabah", "📋 Penilaian Banyak Nasabah", "ℹ️ Tentang Metode"])

# ---- Tab 1 -----------------------------------------------------------------
with tab1:
    c1, c2, c3 = st.columns(3)
    p = c1.number_input("Penghasilan per bulan (Rp)", 0, 1_000_000_000, 8_000_000, 500_000)
    j = c2.number_input("Jumlah pinjaman diajukan (Rp)", 0, 1_000_000_000, 15_000_000, 1_000_000)
    k = c3.number_input("Nilai taksiran jaminan BPKB (Rp)", 0, 5_000_000_000, 100_000_000, 5_000_000)

    mp, mj, mk, tbl, z = inferensi(p, j, k, cfg)

    st.subheader("1️⃣ Fuzzifikasi")
    f1, f2, f3 = st.columns(3)
    for col, nm, m in ((f1, "Penghasilan", mp), (f2, "Pinjaman", mj), (f3, "Jaminan", mk)):
        col.markdown(f"**{nm}**")
        col.write(f"μ Rendah = `{m['Rendah']:.4f}`")
        col.write(f"μ Tinggi = `{m['Tinggi']:.4f}`")

    with st.expander("Lihat grafik fungsi keanggotaan"):
        g1, g2, g3 = st.columns(3)
        for col, nm, (lo, hi), val in ((g1, "penghasilan", cfg["penghasilan"], p),
                                       (g2, "pinjaman", cfg["pinjaman"], j),
                                       (g3, "jaminan", cfg["jaminan"], k)):
            xs = np.linspace(lo * 0.5, hi * 1.2, 120)
            df = pd.DataFrame({"Rendah": [turun(x, lo, hi) for x in xs],
                               "Tinggi": [naik(x, lo, hi) for x in xs]}, index=xs.round(0))
            col.markdown(f"**{nm.capitalize()}** (input: {rp(val)})")
            col.line_chart(df, height=200)

    st.subheader("2️⃣ Inferensi: α-predikat dan nilai z tiap aturan")
    st.dataframe(tbl.style.format({"α (fire strength)": "{:.4f}", "z": "{:.2f}", "α·z": "{:.2f}"}),
                 use_container_width=True, hide_index=True)

    st.subheader("3️⃣ Defuzzifikasi (rata-rata terbobot)")
    sa, saz = tbl["α (fire strength)"].sum(), tbl["α·z"].sum()
    st.latex(rf"z^* = \frac{{\sum \alpha_i z_i}}{{\sum \alpha_i}} = \frac{{{saz:.2f}}}{{{sa:.4f}}} = {z:.2f}")

    st.subheader("4️⃣ Keputusan")
    m1, m2 = st.columns([1, 2])
    m1.metric("Skor kelayakan (z*)", f"{z:.2f}", delta=f"{z - ambang:+.2f} dari ambang {ambang}")
    (m2.success if z >= ambang else m2.error)(f"### {keputusan(z, ambang)}")

# ---- Tab 2 -----------------------------------------------------------------
with tab2:
    st.write("Edit tabel di bawah (tambah/hapus baris bebas), lalu lihat peringkat kelayakan.")
    contoh = pd.DataFrame({
        "Nama": ["Andi", "Budi", "Citra", "Dewi", "Eko"],
        "Penghasilan": [8_000_000, 3_000_000, 6_000_000, 4_500_000, 9_500_000],
        "Pinjaman": [15_000_000, 40_000_000, 20_000_000, 10_000_000, 45_000_000],
        "Jaminan": [100_000_000, 45_000_000, 80_000_000, 30_000_000, 140_000_000],
    })
    data = st.data_editor(contoh, num_rows="dynamic", use_container_width=True)

    hasil = []
    for _, r in data.dropna().iterrows():
        *_, zi = inferensi(r["Penghasilan"], r["Pinjaman"], r["Jaminan"], cfg)
        hasil.append({**r.to_dict(), "Skor z": round(zi, 2), "Keputusan": keputusan(zi, ambang)})
    if hasil:
        out = pd.DataFrame(hasil).sort_values("Skor z", ascending=False).reset_index(drop=True)
        out.insert(0, "Peringkat", out.index + 1)
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.bar_chart(out.set_index("Nama")["Skor z"])
        st.download_button("⬇️ Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "hasil_kelayakan.csv", "text/csv")

# ---- Tab 3 -----------------------------------------------------------------
with tab3:
    st.markdown("""
**Variabel**
- Input: Penghasilan, Jumlah Pinjaman, Nilai Jaminan BPKB (masing-masing himpunan *Rendah* & *Tinggi*, representasi linear).
- Output: skor kelayakan *z* (0–100) dengan himpunan *Tidak Layak* (monoton turun) dan *Layak* (monoton naik).

**Langkah Tsukamoto**
1. Fuzzifikasi → derajat keanggotaan tiap input.
2. Evaluasi 8 aturan IF–THEN, α = min(μ penghasilan, μ pinjaman, μ jaminan).
3. Tiap aturan menghasilkan z_i dari invers fungsi keanggotaan konsekuen.
4. Defuzzifikasi rata-rata terbobot: z* = Σ(α_i·z_i) / Σα_i.
5. Keputusan: z* ≥ ambang → diterima.
""")
    st.markdown("**Basis aturan**")
    st.dataframe(pd.DataFrame(RULES, columns=["Penghasilan", "Pinjaman", "Jaminan", "Keputusan"])
                 .rename_axis("Aturan").reset_index().assign(Aturan=lambda d: "R" + (d["Aturan"] + 1).astype(str)),
                 hide_index=True, use_container_width=True)
    st.caption("Parameter dan aturan adalah asumsi model; sesuaikan dengan kebijakan kredit perusahaan.")
