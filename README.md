# Práctica CBIR

Autores:
- David García Prieto
- Alejandro Gil Castro

Este repositorio contiene la implementación completa de un sistema **CBIR (Content-Based Image Retrieval)** del dataset [[https://www.kaggle.com/datasets/gpiosenka/sports-classification]] usando **FAISS**, incluyendo:

- Preprocesado del dataset  
- Extracción de características (varios extractores)  
- Construcción y almacenamiento de índices FAISS  
- Interfaz de búsqueda (`app.py`)   

---

## 📁 Estructura del repositorio

cbir-faiss-practica/
├─ notebooks/
│ ├─ 3preprocesamiento.ipynb
│ ├─ 4feature_extractors.ipynb
| ├─ 5Faiss_index.ipynb
├─ app.py
├─ requirements.txt
├─ README.md
├─ .gitignore
└─ data/
    └─ database/
        └─ db.csv
        └─ effnet.index
        └─ vgg16.index
        └─ ...
    └─ features/
        └─ path_train.txt
        └─ path_test.txt
        └─ vgg16_train.npy
        └─ ...
    └─ images/
        └─ train/
        └─ test/
    └─ README_data.md

### Carpeta `notebooks/`
Contiene los cuadernos de la práctica:

- **3preprocesamiento.ipynb** → lectura, resize, normalización, etc.  
- **4feature_extractors.ipynb** → implementación de HOG, CNN, etc., y creación de índices FAISS.  
- **5Faiss_index.ipynb** → implementacion de los indices Faiss y base de datos.

### `app.py`
Interfaz de usuario para consultar el sistema CBIR (Streamlit).

---

## Datos necesarios (NO incluidos en el repositorio)

Por tamaño, el índice FAISS y las imágenes **no se incluyen**.  
Debes descargarlos desde el siguiente enlace a google drive:

- **Carpeta data**: *https://drive.google.com/drive/folders/1lAiWUqsPwYwFRzzQFpSveDYUw49RsmNu?usp=sharing* Luego sería descomprimirla y añadirla al proyecto con el nombre data


- Si prefieres descargar las carpetas de `data/` una a una:

    1) `images/`: *https://drive.google.com/drive/folders/1LyOq0meX375hFkEoBrwZ_DRXBRgee94r?usp=sharing*
    
    2) `features/`: *https://drive.google.com/drive/folders/1Ben9S06lKliFnm_6xqNdUeKkgNDR2p1q?usp=sharing*

    3) `database/`: *https://drive.google.com/drive/folders/1911d-yxrPtr6LhHip5CyEkdTS5nESjdu?usp=sharing*

    4) Finalmente habría que colocar las carpetas dentro de  `data/`:


Asegúrate de que las rutas coinciden con las usadas en los notebooks y en `app.py`.

---

## Instalación

### 1) Clonar repositorio

```bash
git clone https://github.com/AlejandroGilC/CBIR
cd CBIR
``` 

### 2) Crear entorno virtual e instalar dependencias:

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
``` 

### 3 Ejecutar Aplicación

```bash
streamlit run app.py
``` 
Esto abrirá una interfaz donde se puede:
- Subir una imagen: Se debe subir una imagen de test (test-{nombre_deporte}{indice}.jpg) se encuentran en /data/images/test
- Extraer sus características
- Consultar en FAISS las imágenes más similares
- Visualizar resultados y métricas
