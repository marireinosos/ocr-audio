import streamlit as st
import os
import time
import glob
import uuid
import random
import cv2
import numpy as np
import pytesseract
from gtts import gTTS
from deep_translator import GoogleTranslator

# ------------------------------------------------------------------
# Configuración general
# ------------------------------------------------------------------
st.set_page_config(page_title="OCR + Traducción + Audio", page_icon="🎙️", layout="wide")

TEMP_DIR = "temp"
os.makedirs(TEMP_DIR, exist_ok=True)

# Mapeo de idiomas visibles -> códigos ISO (traducción) y códigos de Tesseract (OCR)
IDIOMAS = {
    "Ingles":   {"trad": "en", "tess": "eng"},
    "Español":  {"trad": "es", "tess": "spa"},
    "Bengali":  {"trad": "bn", "tess": "ben"},
    "koreano":  {"trad": "ko", "tess": "kor"},
    "Mandarin": {"trad": "zh-CN", "tess": "chi_sim"},
    "Japones":  {"trad": "ja", "tess": "jpn"},
}

PIROPOS_CAMARA = [
    "📸 ¡Wow, te ves muy bien hoy!",
    "✨ La cámara te ama, ¡qué buena toma!",
    "😎 Esa foto podría ir en una revista.",
    "🌟 Sonrisa capturada, ¡nivel profesional!",
    "🔥 Cámara encendida y todo se ve mejor.",
]

ACENTOS = {
    "Default": "com",
    "India": "co.in",
    "United Kingdom": "co.uk",
    "United States": "com",
    "Canada": "ca",
    "Australia": "com.au",
    "Ireland": "ie",
    "South Africa": "co.za",
}


def limpiar_archivos_viejos(dias: int):
    """Borra mp3 con más de `dias` días de antigüedad."""
    ahora = time.time()
    limite = dias * 86400
    for f in glob.glob(f"{TEMP_DIR}/*.mp3"):
        if os.stat(f).st_mtime < ahora - limite:
            os.remove(f)


def preprocesar_imagen(img_bgr: np.ndarray, aplicar_filtro: bool) -> np.ndarray:
    """Convierte a RGB y, si se pide, mejora el contraste para OCR
    (escala de grises + umbral adaptativo, en vez de solo invertir colores)."""
    if aplicar_filtro:
        gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gris = cv2.medianBlur(gris, 3)
        umbral = cv2.adaptiveThreshold(
            gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 11
        )
        return cv2.cvtColor(umbral, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def extraer_texto(img_rgb: np.ndarray, tess_lang: str) -> str:
    try:
        return pytesseract.image_to_string(img_rgb, lang=tess_lang).strip()
    except pytesseract.TesseractError as e:
        st.error(f"Tesseract no pudo procesar la imagen: {e}")
        return ""
    except pytesseract.pytesseract.TesseractNotFoundError:
        st.error(
            "No se encontró el motor Tesseract instalado en el sistema. "
            "Instálalo con `apt-get install tesseract-ocr tesseract-ocr-<idioma>`."
        )
        return ""


def traducir_y_hablar(texto: str, idioma_entrada: str, idioma_salida: str, tld: str):
    texto_traducido = GoogleTranslator(source=idioma_entrada, target=idioma_salida).translate(texto)
    nombre = f"{uuid.uuid4().hex[:10]}.mp3"
    ruta = os.path.join(TEMP_DIR, nombre)
    gTTS(texto_traducido, lang=idioma_salida, tld=tld, slow=False).save(ruta)
    return ruta, texto_traducido


def leer_texto_original(texto: str, idioma_tts: str, tld: str) -> str:
    """Genera audio del texto tal cual salió del OCR, sin traducirlo."""
    nombre = f"{uuid.uuid4().hex[:10]}.mp3"
    ruta = os.path.join(TEMP_DIR, nombre)
    gTTS(texto, lang=idioma_tts, tld=tld, slow=False).save(ruta)
    return ruta


# ------------------------------------------------------------------
# Estado de sesión
# ------------------------------------------------------------------
if "texto_ocr" not in st.session_state:
    st.session_state.texto_ocr = ""
if "historial" not in st.session_state:
    st.session_state.historial = []  # lista de dicts: {original, traducido, audio}

limpiar_archivos_viejos(7)

# ------------------------------------------------------------------
# Encabezado
# ------------------------------------------------------------------
st.title("🎙️ Reconocimiento de texto Mari Reinoso")
st.subheader("Convierte imágenes en texto, tradúcelo y escúchalo en voz alta")

# ------------------------------------------------------------------
# Sidebar: procesamiento de imagen
# ------------------------------------------------------------------
with st.sidebar:
    st.subheader("📷 Procesamiento de imagen")
    aplicar_filtro = st.radio(
        "Mejorar imagen para OCR (escala de grises + umbral)",
        ("Sí", "No"),
    ) == "Sí"

# ------------------------------------------------------------------
# Fuente de la imagen: cámara o archivo (con pestañas, sin pisarse)
# ------------------------------------------------------------------
tab_camara, tab_archivo = st.tabs(["📸 Cámara", "🖼️ Cargar archivo"])

img_rgb = None

with tab_camara:
    foto = st.camera_input("Toma una foto")
    if foto is not None:
        if "piropo_actual" not in st.session_state:
            st.session_state.piropo_actual = random.choice(PIROPOS_CAMARA)
        st.success(st.session_state.piropo_actual)
        bytes_data = foto.getvalue()
        img_bgr = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        img_rgb = preprocesar_imagen(img_bgr, aplicar_filtro)
    else:
        st.session_state.pop("piropo_actual", None)

with tab_archivo:
    bg_image = st.file_uploader("Cargar imagen:", type=["png", "jpg", "jpeg"])
    if bg_image is not None:
        st.image(bg_image, caption="Imagen cargada", use_container_width=True)
        file_bytes = np.frombuffer(bg_image.read(), np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            st.error("No se pudo leer la imagen. Prueba con otro archivo.")
        else:
            img_rgb = preprocesar_imagen(img_bgr, aplicar_filtro)

# ------------------------------------------------------------------
# Sidebar: parámetros de traducción (definidos aquí para usarlos abajo)
# ------------------------------------------------------------------
with st.sidebar:
    st.subheader("🌐 Parámetros de traducción")

    in_lang = st.selectbox("Seleccione el lenguaje de entrada", list(IDIOMAS.keys()))
    out_lang = st.selectbox("Seleccione el lenguaje de salida", list(IDIOMAS.keys()), index=1)

    acento_nombre = st.selectbox("Seleccione el acento", list(ACENTOS.keys()))
    tld = ACENTOS[acento_nombre]

    mostrar_texto = st.checkbox("Mostrar texto traducido", value=True)

# ------------------------------------------------------------------
# OCR: extrae texto de la imagen disponible
# ------------------------------------------------------------------
if img_rgb is not None:
    with st.spinner("Extrayendo texto de la imagen..."):
        texto_detectado = extraer_texto(img_rgb, IDIOMAS[in_lang]["tess"])
    if texto_detectado:
        st.session_state.texto_ocr = texto_detectado
    else:
        st.warning("No se detectó texto en la imagen (o el idioma seleccionado no coincide).")

# ------------------------------------------------------------------
# Texto editable antes de convertir
# ------------------------------------------------------------------
st.markdown("### 📝 Texto detectado (puedes editarlo antes de convertir)")
st.session_state.texto_ocr = st.text_area(
    "Texto", value=st.session_state.texto_ocr, height=150, label_visibility="collapsed"
)

col_leer, col_convertir = st.columns(2)

with col_leer:
    if st.button("👂 Escuchar texto tal cual (sin traducir)"):
        texto = st.session_state.texto_ocr.strip()
        if not texto:
            st.error("No hay texto para leer todavía.")
        else:
            with st.spinner("Generando audio..."):
                try:
                    ruta_lectura = leer_texto_original(texto, IDIOMAS[in_lang]["trad"], tld)
                    with open(ruta_lectura, "rb") as f:
                        st.audio(f.read(), format="audio/mp3")
                except Exception as e:
                    st.error(f"No se pudo generar el audio: {e}")

# ------------------------------------------------------------------
# Conversión a audio (con traducción)
# ------------------------------------------------------------------
with col_convertir:
    convertir_clicked = st.button("🔊 Traducir y convertir a audio", type="primary")

if convertir_clicked:
    texto = st.session_state.texto_ocr.strip()
    if not texto:
        st.error("No hay texto para convertir. Carga una imagen o escribe algo primero.")
    else:
        with st.spinner("Traduciendo y generando audio..."):
            try:
                ruta_audio, texto_traducido = traducir_y_hablar(
                    texto, IDIOMAS[in_lang]["trad"], IDIOMAS[out_lang]["trad"], tld
                )
            except Exception as e:
                st.error(f"Ocurrió un error al traducir o generar el audio: {e}")
                ruta_audio, texto_traducido = None, None

        if ruta_audio:
            st.markdown("## 🎧 Tu audio")
            with open(ruta_audio, "rb") as f:
                audio_bytes = f.read()
            st.audio(audio_bytes, format="audio/mp3")
            st.download_button(
                "⬇️ Descargar audio", data=audio_bytes,
                file_name="audio_traducido.mp3", mime="audio/mp3"
            )

            if mostrar_texto:
                st.markdown("## 📄 Texto traducido")
                st.write(texto_traducido)

            st.session_state.historial.insert(0, {
                "original": texto[:60] + ("..." if len(texto) > 60 else ""),
                "traducido": texto_traducido,
                "audio": audio_bytes,
            })

# ------------------------------------------------------------------
# Historial de la sesión (algo "creativo" extra)
# ------------------------------------------------------------------
if st.session_state.historial:
    st.markdown("---")
    st.markdown("### 🕘 Historial de esta sesión")
    for i, item in enumerate(st.session_state.historial[:5]):
        with st.expander(f"{i+1}. {item['original']}"):
            st.write(item["traducido"])
            st.audio(item["audio"], format="audio/mp3") 
