# CBIR con FAISS – Práctica

Este repositorio contiene la implementación completa de un sistema **CBIR (Content-Based Image Retrieval)** usando **FAISS**, incluyendo:

- Preprocesado del dataset  
- Extracción de características (varios extractores)  
- Construcción y almacenamiento de índices FAISS  
- Interfaz de búsqueda (`app.py`)  
- Evaluación del rendimiento  

---

## 📁 Estructura del repositorio

cbir-faiss-practica/
├─ notebooks/
│ ├─ 01_preprocesado.ipynb
│ ├─ 02_extractores.ipynb
│ └─ 03_app_experimentos.ipynb (opcional)
├─ app.py
├─ requirements.txt
├─ README.md
├─ .gitignore
└─ data/
└─ README_data.md

### Carpeta `notebooks/`
Contiene los cuadernos de la práctica:

- **01_preprocesado.ipynb** → lectura, resize, normalización, etc.  
- **02_extractores.ipynb** → implementación de HOG, CNN, etc., y creación de índices FAISS.  
- **03_app_experimentos.ipynb** → pruebas opcionales.

### `app.py`
Interfaz de usuario para consultar el sistema CBIR (Streamlit).

---

## 📦 Datos necesarios (NO incluidos en el repositorio)

Por tamaño, el índice FAISS y las imágenes **no se incluyen**.  
Debes descargarlos desde enlaces públicos:

- **Dataset de imágenes** → *https://drive.google.com/drive/folders/1aoAv_2VjEczMRXvZK7ESOwVPgBZTE3qM?usp=sharing*  
- **Índice FAISS** → *https://drive.google.com/drive/folders/1gt1VSUBhVeVVF00SOU5K1muwbZ8qbzF8?usp=sharing*  

Coloca ambos dentro de la carpeta `data/`:

data/
├─ index.faiss (o varios índices)
└─ images/
├─ img_0001.jpg
├─ img_0002.jpg
└─ ...

Asegúrate de que las rutas coinciden con las usadas en los notebooks y en `app.py`.

---

## 🔧 Instalación

Se recomienda usar un entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv/Scripts/activate
pip install -r requirements.txt
``` 

### Ejecutar los notebooks 

```bash
jupyter notebook nombre_cuaderno
``` 

### Ejecutar Aplicación

```bash
streamlit run app.py
``` 
Esto abrirá una interfaz donde se puede:
- Subir una imagen
- Extraer sus características
- Consultar en FAISS las imágenes más similares
- Visualizar resultados y métricas
