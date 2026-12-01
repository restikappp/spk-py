"""
PilihTerbaik - SPK pemilihan guru dan pegawai terbaik (metode MOORA)
Jurnal acuan: Manurung (2018), Jurnal SIMETRIS 9(1), 701-706.

Cara menjalankan:
    pip install streamlit pandas numpy
    streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------
# 1. DATA AWAL (Tabel 1 dan Tabel 3 pada jurnal)
# ---------------------------------------------------------------
NAMA_KRITERIA = [
    "Common Sense", "Verbalisasi Ide", "Sistematika Berpikir",
    "Penalaran dan Solusi Real", "Konsentrasi", "Logika Praktis",
    "Fleksibilitas Berpikir", "Imajinasi Kreatif", "Antisipasi",
    "Potensi Kecerdasan", "Energi Psikis", "Ketelitian dan Tanggung Jawab",
    "Kehati-hatian, Pengendalian Perasaan", "Dorongan Berprestasi",
    "Vitalitas dan Perencanaan", "Dominance", "Influence", "Steadiness",
    "Compliance",
]
DATA_ALTERNATIF = {
    "Adi Sitorus, S.Pd":        [90, 95, 90, 95, 95, 85, 90, 90, 90, 90, 95, 90, 90, 95, 85, 85, 95, 90, 95],
    "Lestari Hutagalung, S.Pd": [90, 90, 80, 90, 90, 85, 85, 80, 85, 90, 90, 85, 90, 80, 90, 85, 90, 85, 90],
    "Dame Sirait, S.Pd":        [80, 80, 90, 90, 80, 80, 90, 80, 90, 85, 80, 85, 85, 80, 80, 90, 80, 85, 90],
    "Dedi Sitanggang, S.Pd":    [90, 85, 90, 90, 80, 80, 80, 80, 90, 85, 85, 90, 80, 85, 85, 80, 95, 80, 90],
}
ATRIBUT = ["Keuntungan", "Biaya"]


def kode_kolom(n):
    """Kode kriteria berdasarkan urutan baris: C1, C2, ..., Cn."""
    return [f"C{i + 1}" for i in range(n)]


def data_awal():
    crit = pd.DataFrame({
        "Kriteria": NAMA_KRITERIA,
        "Atribut": ["Keuntungan"] * len(NAMA_KRITERIA),  # semua benefit (jurnal)
        "Bobot": [1.0] * len(NAMA_KRITERIA),             # bobot 1 = persamaan 3 jurnal
    })
    alt = pd.DataFrame([[nama] + nilai for nama, nilai in DATA_ALTERNATIF.items()],
                       columns=["Nama"] + kode_kolom(len(NAMA_KRITERIA)))
    return crit, alt


# ---------------------------------------------------------------
# 2. INTI PERHITUNGAN MOORA
# ---------------------------------------------------------------
def moora(crit, alt):
    """Mengembalikan (penyebut, matriks normalisasi, tabel hasil berperingkat)."""
    kode = kode_kolom(len(crit))

    # Langkah 2: matriks keputusan X (baris = alternatif, kolom = kriteria)
    X = alt[kode].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Langkah 3: normalisasi  x* = x / akar(jumlah kuadrat satu kolom)
    penyebut = np.sqrt((X ** 2).sum())
    norm = X.div(penyebut.replace(0, np.nan)).fillna(0.0)

    # Langkah 4: optimasi  Yi = sum(w*x*) benefit - sum(w*x*) cost
    bobot = pd.to_numeric(crit["Bobot"], errors="coerce").fillna(0.0).to_numpy()
    is_cost = (crit["Atribut"] == "Biaya").to_numpy()
    terbobot = norm * bobot                      # w * x*
    sum_benefit = terbobot.loc[:, ~is_cost].sum(axis=1)
    sum_cost = terbobot.loc[:, is_cost].sum(axis=1)

    hasil = pd.DataFrame({
        "Nama": alt["Nama"].to_numpy(),
        "Σ Keuntungan": sum_benefit.to_numpy(),
        "Σ Biaya": sum_cost.to_numpy(),
        "Yi": (sum_benefit - sum_cost).to_numpy(),
    })

    # Langkah 5: peringkat dari Yi terbesar (nilai sama = peringkat sama)
    hasil["Peringkat"] = hasil["Yi"].round(6).rank(ascending=False, method="min").astype(int)
    hasil = hasil.sort_values(["Peringkat", "Nama"]).reset_index(drop=True)
    return penyebut, norm, hasil


# ---------------------------------------------------------------
# 3. ANTARMUKA STREAMLIT
# ---------------------------------------------------------------
def selaraskan(alt, kode):
    """Samakan kolom tabel alternatif dengan jumlah kriteria saat ini."""
    alt = alt.copy()
    if "Nama" not in alt:
        alt.insert(0, "Nama", "")
    for k in kode:
        if k not in alt:
            alt[k] = 0.0
    return alt[["Nama"] + kode]


def main():
    st.set_page_config(page_title="PilihTerbaik - MOORA", page_icon="🏅", layout="wide")
    st.title("🏅 PilihTerbaik")
    st.caption("SPK pemilihan guru dan pegawai terbaik dengan metode MOORA")

    # Simpan data di session_state agar tidak hilang saat halaman dimuat ulang
    if "crit_live" not in st.session_state:
        crit, alt = data_awal()
        st.session_state.update(crit_base=crit, crit_live=crit,
                                alt_base=alt, alt_live=alt, alt_n=len(crit))

    tab1, tab2, tab3 = st.tabs(["1 · Kriteria", "2 · Alternatif", "3 · Hasil & Peringkat"])

    # ---- Tab Kriteria ----
    with tab1:
        st.write("Atribut **Keuntungan** dijumlahkan, **Biaya** dikurangkan. "
                 "Bobot 1 untuk semua kriteria sama dengan persamaan 3 jurnal. "
                 "Kode kriteria mengikuti urutan baris (C1, C2, ...).")
        crit = st.data_editor(
            st.session_state.crit_base, num_rows="dynamic", use_container_width=True,
            key="ed_crit",
            column_config={
                "Atribut": st.column_config.SelectboxColumn(options=ATRIBUT, required=True),
                "Bobot": st.column_config.NumberColumn(min_value=0.0, step=0.1),
            })
        crit = crit.reset_index(drop=True)
        crit["Kriteria"] = crit["Kriteria"].fillna("")
        crit["Atribut"] = crit["Atribut"].where(crit["Atribut"].isin(ATRIBUT), "Keuntungan")
        crit["Bobot"] = pd.to_numeric(crit["Bobot"], errors="coerce").fillna(1.0)
        st.session_state.crit_live = crit
        if st.button("Muat ulang data jurnal"):
            st.session_state.clear()
            st.rerun()

    n = len(st.session_state.crit_live)
    kode = kode_kolom(n)

    # ---- Tab Alternatif ----
    with tab2:
        if n == 0:
            st.warning("Tambahkan minimal satu kriteria.")
        else:
            if st.session_state.alt_n != n:     # jumlah kriteria berubah
                st.session_state.alt_base = selaraskan(st.session_state.alt_live, kode)
                st.session_state.alt_n = n
            st.write("Isi nilai tiap kriteria (misalnya skala 0-100). Tambah baris untuk alternatif baru.")
            cfg = {k: st.column_config.NumberColumn(
                       k, help=str(st.session_state.crit_live["Kriteria"].iloc[i]),
                       min_value=0.0, step=1.0)
                   for i, k in enumerate(kode)}
            alt = st.data_editor(st.session_state.alt_base, num_rows="dynamic",
                                 use_container_width=True, key=f"ed_alt_{n}",
                                 column_config=cfg)
            alt = alt.reset_index(drop=True)
            alt["Nama"] = alt["Nama"].fillna("").astype(str)
            st.session_state.alt_live = alt

    # ---- Tab Hasil ----
    with tab3:
        crit = st.session_state.crit_live
        alt = st.session_state.alt_live
        alt = alt[alt["Nama"].str.strip() != ""].reset_index(drop=True) if n else alt
        if n == 0 or alt.empty:
            st.info("Belum ada data kriteria atau alternatif.")
            return
        alt = selaraskan(alt, kode)
        penyebut, norm, hasil = moora(crit, alt)

        terbaik = hasil[hasil["Peringkat"] == 1]
        st.success("🏆 Rekomendasi terbaik: **" + " / ".join(terbaik["Nama"]) +
                   f"**  (Yi = {terbaik['Yi'].iloc[0]:.2f})")

        st.subheader("Peringkat")
        st.dataframe(hasil[["Peringkat", "Nama", "Σ Keuntungan", "Σ Biaya", "Yi"]]
                     .style.format({"Σ Keuntungan": "{:.3f}", "Σ Biaya": "{:.3f}", "Yi": "{:.4f}"}),
                     use_container_width=True, hide_index=True)
        st.bar_chart(hasil.set_index("Nama")["Yi"])

        with st.expander("Langkah 1: matriks keputusan (X)"):
            st.dataframe(alt.set_index("Nama"), use_container_width=True)
        with st.expander("Langkah 2: normalisasi  x* = x / akar(Σx²)"):
            tampil = norm.copy()
            tampil.index = alt["Nama"]
            tampil.loc["Penyebut"] = penyebut
            st.dataframe(tampil.style.format("{:.3f}"), use_container_width=True)
        with st.expander("Langkah 3: Yi = Σ benefit − Σ cost"):
            for _, r in hasil.iterrows():
                st.write(f"**{r['Nama']}**: {r['Σ Keuntungan']:.3f} − {r['Σ Biaya']:.3f} = **{r['Yi']:.3f}**")

        st.download_button("Unduh hasil (CSV)",
                           hasil.to_csv(index=False, sep=";", decimal=","),
                           file_name="hasil_moora.csv", mime="text/csv")


if __name__ == "__main__":
    main()
