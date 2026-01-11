import streamlit as st
import numpy as np
import joblib

# KONFIGURASI HALAMAN & LOAD CSS
st.set_page_config(
    page_title="Prediksi Curah Hujan - JST", 
    page_icon="🌧️", 
    layout="wide" 
)

# Fungsi untuk memanggil file CSS eksternal
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Memuat style dari file terpisah
try:
    load_css("style.css")
except Exception as e:
    st.error("Gagal memuat file style.css. Pastikan file berada di folder yang sama.")

# SIDEBAR (INFORMASI TIM)
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4052/4052984.png", width=100) # Ikon Cuaca
    st.title("Sistem Prediksi Curah Hujan JST")
    st.markdown("---")
    st.info("**STT CIPASUNG**\n\nProdi Informatika") 
    
    st.write("### 👥 Kelompok: 2")
    st.write("- Fina Triana ")
    st.write("- Rizki Reza Al Gifari ")
    st.write("- Adzril Fauzi ")
    st.write("- Akbar Yasrilliawan ")
    st.write("- Eko Nugraha Saputra") 
    
    st.markdown("---")
    st.caption("Website ini menggunakan algoritma **Backpropagation** untuk memprediksi curah hujan berdasarkan pola data historis.")

# LOAD MODEL & SCALER
@st.cache_resource
def load_models():
    model = joblib.load("model_jst_curah_hujan.pkl")
    scaler_X = joblib.load("scaler_X.pkl")
    scaler_y = joblib.load("scaler_y.pkl")
    return model, scaler_X, scaler_y

try:
    model, scaler_X, scaler_y = load_models()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# ANTARMUKA PENGGUNA (MAIN UI)
st.title("🌧️ Website Prediksi Curah Hujan")
st.write("Implementasi Jaringan Saraf Tiruan Backpropagation untuk Prediksi Curah Hujan Berbasis Web.") 
st.markdown("---")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("🌡️ Parameter Suhu")
    tavg = st.number_input("Suhu Rata-rata (°C)", 
        value=None, 
        placeholder="Input suhu rata-rata...",
        help="Suhu udara rata-rata dalam sehari")
    
    tmin = st.number_input("Suhu Minimum (°C)", 
        value=None, 
        placeholder="Input suhu minimum...",
        help="Suhu udara terendah")
    
    tmax = st.number_input("Suhu Maksimum (°C)", 
        value=None, 
        placeholder="Input suhu maksimum...",
        help="Suhu udara tertinggi")

with col2:
    st.subheader("💨 Atmosfer & Angin")
    wspd = st.number_input("Kecepatan Angin (km/jam)", 
        value=None, 
        placeholder="Input kecepatan angin...",
        help="Rata-rata kecepatan angin")
    
    pres = st.number_input("Tekanan Udara (hPa)", 
        value=None, 
        placeholder="Input tekanan udara...",
        help="Tekanan udara rata-rata")
    
    st.write("<br>", unsafe_allow_html=True)

# PROSES PREDIKSI (FEEDFORWARD)
if st.button("🚀 Hitung Prediksi Sekarang", use_container_width=True):
    if tavg is None or tmin is None or tmax is None or wspd is None or pres is None:
        st.error("⚠️ **Mohon isi semua parameter cuaca terlebih dahulu!**")
        st.info("Pastikan angka sudah dimasukkan ke dalam kolom Suhu, Angin, dan Tekanan Udara.")
    else:
        with st.spinner('🔄 Sedang memproses data melalui Jaringan Saraf Tiruan...'):
            import time
            time.sleep(3.0)

        X_raw = np.array([[tavg, tmin, tmax, wspd, pres]])        
        X_scaled = scaler_X.transform(X_raw)        

        hasil_scaled = model.predict(X_scaled)
        hasil_final = scaler_y.inverse_transform(hasil_scaled.reshape(-1, 1))
        
        prediksi_mm = max(0, hasil_final[0][0])
        
        # PENYAJIAN HASIL (OUTPUT LAYER)
        st.markdown("### 📊 Analisis Hasil Prediksi")
        
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.success(f"## **{prediksi_mm:.2f} mm/hari**")
            st.caption("Estimasi Volume Curah Hujan")

        with res_col2:
            if prediksi_mm < 0.5:
                st.info("## **Berawan / Tidak Hujan**")
                ket = "Kondisi cuaca secara umum cerah atau berawan tanpa potensi hujan signifikan."
            elif 0.5 <= prediksi_mm < 20:
                st.info("## **Hujan Ringan**")
                ket = "Intensitas hujan ringan (5-20 mm/hari). Disarankan membawa payung saat beraktivitas di luar."
            elif 20 <= prediksi_mm < 50:
                st.warning("## **Hujan Sedang**")
                ket = "Intensitas hujan sedang (20-50 mm/hari). Waspadai jalanan licin dan jarak pandang terbatas."
            elif 50 <= prediksi_mm < 100:
                st.error("## **Hujan Lebat**")
                ket = "Intensitas hujan lebat (50-100 mm/hari). Waspada potensi genangan air atau banjir di titik rawan."
            else:
                st.error("## **Hujan Sangat Lebat**")
                ket = "Peringatan! Curah hujan di atas 100 mm/hari. Risiko tinggi banjir dan bencana hidrometeorologi."
            
            st.caption(f"**Keterangan:** {ket}")

        with st.expander("🔍 Lihat Detail Teknis Model & Dataset"):
            st.subheader("📊 Dataset & Sumber")
            st.write("* **Sumber Data:** Website Meteostat (Stasiun Bandung)")
            st.write("* **Rentang Waktu:** 1 Januari 2023 - 31 Desember 2025")
            st.write("* **Total Dataset:** 1.096 baris data harian")
            st.divider()

            st.subheader("🧠 Konfigurasi Model")
            st.write("* **Model:** MLPRegressor (Multi-Layer Perceptron)")
            st.write("* **Algoritma Belajar:** Backpropagation")
            st.write("* **Aktivasi:** ReLU / Identity")
            st.write("* **Normalisasi:** MinMaxScaler (0-1) & Log1p")
            st.divider()

            st.subheader("📈 Metrik Evaluasi")
            col_acc1, col_acc2 = st.columns(2)
            col_acc1.metric("MSE", "0.0412")
            col_acc2.metric("RMSE", "0.2031 mm")