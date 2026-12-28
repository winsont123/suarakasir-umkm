from datetime import datetime
import hashlib

import pandas as pd
import streamlit as st

from asr_engines import ProductionASR, resolve_production_assets
from rag_v2 import SuaraKasirRAG

st.set_page_config(
    page_title="SuaraKasir | Kasir Suara UMKM",
    page_icon="🧾",
    layout="centered",
)


@st.cache_resource(show_spinner="Menyiapkan mesin SuaraKasir...")
def load_engines():
    model_dir, catalog_path, source_label = resolve_production_assets()
    asr = ProductionASR(model_dir, source_label=source_label)
    rag = SuaraKasirRAG(catalog_path)
    return asr, rag


def format_rp(amount: int) -> str:
    return f"Rp {int(amount):,}".replace(",", ".")


def merge_into_cart(new_items):
    """Gabungkan pesanan baru ke keranjang berjalan."""
    for item in new_items:
        matched = False
        for existing in st.session_state.cart:
            if existing["Produk"] == item["Produk"] and existing["Satuan"] == item["Satuan"]:
                existing["Jumlah"] += item["Jumlah"]
                existing["Subtotal"] = existing["Jumlah"] * existing["Harga Satuan"]
                matched = True
                break
        if not matched:
            st.session_state.cart.append(dict(item))


def build_receipt_text(cart, total_rp: int) -> str:
    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    lines = [
        "====================================",
        "         STRUK SUARAKASIR           ",
        f"Waktu : {now}",
        "====================================",
    ]
    for it in cart:
        lines.append(f"{it['Produk']}")
        lines.append(
            f"  {it['Jumlah']} {it['Satuan']} x {format_rp(it['Harga Satuan'])} = {format_rp(it['Subtotal'])}"
        )
    lines.extend([
        "....................................",
        f"TOTAL TAGIHAN : {format_rp(total_rp)}",
        "====================================",
        "   Terima kasih telah berbelanja!   ",
    ])
    return "\n".join(lines)


def reset_transaction():
    st.session_state.cart = []
    st.session_state.last_transcript = ""
    st.session_state.last_unknown = []
    st.session_state.last_audio_hash = None
    st.session_state.reset_counter += 1


# Inisialisasi state
if "cart" not in st.session_state:
    st.session_state.cart = []
if "last_transcript" not in st.session_state:
    st.session_state.last_transcript = ""
if "last_unknown" not in st.session_state:
    st.session_state.last_unknown = []
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "reset_counter" not in st.session_state:
    st.session_state.reset_counter = 0

asr, rag = load_engines()

# === HEADER UMKM ===
st.title("🧾 SuaraKasir")
st.caption("Kasir pintar berbasis suara untuk UMKM. Sebutkan pesanan, struk langsung tercatat otomatis.")

tab_kasir, tab_katalog = st.tabs(["🎙️ Kasir Suara", "📦 Daftar Katalog & Harga"])

# ==========================================
# TAB 1: KASIR SUARA
# ==========================================
with tab_kasir:
    st.markdown("#### 1. Sebutkan Pesanan Pelanggan")
    st.info(
        'Contoh: *"Surya dua belas dua bungkus sama kapal api mix tiga renteng, terus dua lembar panadol"*'
    )

    audio_val = st.audio_input(
        "Tekan ikon mikrofon untuk mulai merekam pesanan",
        key=f"audio_in_{st.session_state.reset_counter}",
    )

    if audio_val is not None:
        audio_bytes = audio_val.getvalue()
        audio_hash = hashlib.md5(audio_bytes).hexdigest()

        if audio_hash != st.session_state.last_audio_hash:
            with st.spinner("Mendengarkan dan mencatat pesanan..."):
                transcript, elapsed, _ = asr.transcribe_bytes(audio_bytes)
                result = rag.extract_order(transcript)

            st.session_state.last_audio_hash = audio_hash
            st.session_state.last_transcript = transcript
            st.session_state.last_unknown = result["unknown_items"]

            if result["items"]:
                merge_into_cart(result["items"])
                st.toast(f"{len(result['items'])} item ditambahkan ke struk ({elapsed:.1f} dtk).")
            elif not result["unknown_items"]:
                st.warning("Suara belum terbaca sebagai pesanan. Coba ucapkan lebih dekat ke mikrofon.")

    # Fallback input teks
    with st.expander("⌨️ Atau ketik pesanan manual (opsional)"):
        manual_txt = st.text_input(
            "Ketik kalimat pesanan",
            placeholder="Contoh: dua dus aqua enam ratus mili sama satu lembar panadol",
            key=f"manual_txt_{st.session_state.reset_counter}",
        )
        if st.button("Catat Pesanan Teks", use_container_width=True) and manual_txt.strip():
            result = rag.extract_order(manual_txt.strip())
            st.session_state.last_transcript = manual_txt.strip()
            st.session_state.last_unknown = result["unknown_items"]
            if result["items"]:
                merge_into_cart(result["items"])
            st.rerun()

    # Tampilkan hasil dengar terakhir
    if st.session_state.last_transcript:
        st.caption(f'🗣️ **Terdengar:** "{st.session_state.last_transcript}"')

    # === PERINGATAN PRODUK TIDAK ADA DI KATALOG (OOC) ===
    if st.session_state.last_unknown:
        st.warning("⚠️ **Produk tidak ditemukan di katalog** (tidak dimasukkan ke total struk):")
        for unk in st.session_state.last_unknown:
            qty_unit = f"{unk['qty']} {unk['unit']}" if unk["unit"] != "-" else f"{unk['qty']}x"
            st.markdown(
                f"* **{unk['spoken_item']}** ({qty_unit}): tidak tersedia di katalog toko. "
                f"*(Apakah maksud Anda **{unk['closest_sku']}**?)*"
            )

    st.divider()

    # === STRUK / KERANJANG BELANJA ===
    st.markdown("#### 2. Struk Belanja Saat Ini")

    if not st.session_state.cart:
        st.caption("Keranjang masih kosong. Rekam pesanan untuk mulai membuat struk.")
    else:
        df_cart = pd.DataFrame(st.session_state.cart)[["Produk", "Satuan", "Jumlah", "Harga Satuan", "Subtotal"]]
        edited_df = st.data_editor(
            df_cart,
            use_container_width=True,
            hide_index=True,
            num_rows="dynamic",
            column_config={
                "Produk": st.column_config.TextColumn("Produk", disabled=True),
                "Satuan": st.column_config.TextColumn("Satuan", disabled=True),
                "Jumlah": st.column_config.NumberColumn("Jumlah", min_value=1, step=1),
                "Harga Satuan": st.column_config.NumberColumn("Harga (Rp)", format="Rp %d", disabled=True),
                "Subtotal": st.column_config.NumberColumn("Subtotal (Rp)", format="Rp %d", disabled=True),
            },
            key=f"cart_editor_{st.session_state.reset_counter}",
        )

        updated_cart = []
        for _, row in edited_df.iterrows():
            if pd.isna(row["Produk"]) or pd.isna(row["Jumlah"]) or int(row["Jumlah"]) <= 0:
                continue
            qty_int = int(row["Jumlah"])
            price_int = int(row["Harga Satuan"])
            updated_cart.append({
                "Produk": str(row["Produk"]),
                "Satuan": str(row["Satuan"]),
                "Jumlah": qty_int,
                "Harga Satuan": price_int,
                "Subtotal": qty_int * price_int,
            })

        if updated_cart != st.session_state.cart:
            st.session_state.cart = updated_cart
            st.rerun()

        total_rp = sum(it["Subtotal"] for it in st.session_state.cart)
        st.metric(label="TOTAL TAGIHAN", value=format_rp(total_rp))

        col1, col2 = st.columns(2)
        with col1:
            receipt_txt = build_receipt_text(st.session_state.cart, total_rp)
            st.download_button(
                "⬇️ Unduh Struk (.txt)",
                data=receipt_txt,
                file_name=f"struk_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True,
                type="primary",
            )
        with col2:
            if st.button("🗑️ Transaksi Baru (Reset)", use_container_width=True):
                reset_transaction()
                st.rerun()

# ==========================================
# TAB 2: DAFTAR KATALOG & HARGA
# ==========================================
with tab_katalog:
    st.markdown("#### Katalog Produk Terdaftar")
    st.caption("Produk di luar daftar ini akan otomatis ditandai sebagai tidak tersedia saat pesanan direkam.")

    rows = []
    for c in rag.catalog:
        price_str = " | ".join(f"{u}: {format_rp(p)}" for u, p in c["prices"].items())
        rows.append({"Kode": c["sku_id"], "Nama Produk": c["name"], "Daftar Harga per Satuan": price_str})

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("🔧 Info Sistem (Khusus Pengembang)"):
        info = asr.model_info
        st.write(f"**Sumber Model:** {info['source']}")
        st.write(f"**Folder Aktif:** `{info['folder_name']}`")
        st.write(f"**Ukuran `model.bin`:** {info['model_bin_mb']} MB ({info['compute_type']})")
        st.write(f"**SHA-256 (`model.bin`):** `{info['sha256_short']}`")
        st.caption(f"Path penuh: `{info['full_path']}`")
