import time
import torch
import faiss
import pathlib
from PIL import Image
import numpy as np
import pandas as pd
import os
import time

import streamlit as st
from streamlit_cropper import st_cropper

import cv2
import torch.nn as nn
from torchvision import models, transforms


os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

st.set_page_config(layout="wide")

device = torch.device('cpu')

FILES_PATH = str(pathlib.Path().resolve())

# Path in which the images should be located
IMAGES_PATH = os.path.join(FILES_PATH, 'data', 'images', 'train')
# Path in which the database should be located
DB_PATH = os.path.join(FILES_PATH, 'data','database')

FEATURES_PATH = os.path.join(FILES_PATH, 'data','features')

DB_FILE = 'db.csv' # name of the database

# --- Extractores ---------------------------------

# Transformaciones para las cnn preentrenadas
cnn_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# ResNet18
resnet18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
resnet18.fc = nn.Identity()  

# EfficientNet B0
effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
effnet.classifier[1] = nn.Identity()

# VGG16
vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
vgg16.classifier[6] = nn.Identity()

for model in [resnet18, effnet, vgg16]:
    model.eval()
    model.to(device)

def extract_cnn_features(img, model):

    img = img.convert("RGB")

    img = cnn_transform(img)
    img = img.unsqueeze(0).to(device) 

    with torch.no_grad():
        vector = model(img)

    vector = vector.squeeze(0).cpu().numpy().astype("float32")
    return vector    



# HSV

def get_hsv_feature(img):
    
    img = img.convert("RGB")
    img_np = np.array(img)

    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [img_hsv],
        [0, 1, 2],          
        None,
        [8, 4, 3],          
        [0, 180, 0, 256, 0, 256] 
    )
    # normalizamos el histograma
    hist = cv2.normalize(hist, None).flatten().astype("float32")
    return hist 

# HOG
hog = cv2.HOGDescriptor()

def get_hog_feature(img):

    img = img.convert("RGB")
    img_np = np.array(img)

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (64, 128))

    vector = hog.compute(gray)
    vector = vector.flatten().astype("float32")

    # normalizamos el vector
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm

    return vector

# ---------- LABELS (TRAIN Y TEST) -----------------
labels_train = np.load(os.path.join(FEATURES_PATH, 'labels_train.npy'))
labels_test = np.load(os.path.join(FEATURES_PATH, 'labels_test.npy'))
class_names = np.load(os.path.join(FEATURES_PATH, "class_names.npy"), allow_pickle=True).tolist()

# Features de test
resnet18_test = np.load(os.path.join(FEATURES_PATH, "resnet18_test.npy")).astype("float32")
effnet_test   = np.load(os.path.join(FEATURES_PATH, "effnet_test.npy")).astype("float32")
vgg16_test    = np.load(os.path.join(FEATURES_PATH, "vgg16_test.npy")).astype("float32")
hsv_test      = np.load(os.path.join(FEATURES_PATH, "hsv_test.npy")).astype("float32")
hog_test      = np.load(os.path.join(FEATURES_PATH, "hog_test.npy")).astype("float32")

# funcion para evaluar el rendiemiento
def extractor_evaluator(nombre_extractor, top_k=5):
    """
    Función que calcula la precisión media de un extractor de características
    en el conjunto de test, usando k vecinos.
    Devuelve un número entre 0 y 1.
    """

    if nombre_extractor == "ResNet18":
        vectores_test = resnet18_test
        index_name = "resnet18.index"
    elif nombre_extractor == "HOG":
        vectores_test = hog_test
        index_name = "hog.index"
    elif nombre_extractor == "EfficientNet-B0":
        vectores_test = effnet_test
        index_name = "effnet.index"
    elif nombre_extractor == "VGG16":
        vectores_test = vgg16_test
        index_name = "vgg16.index"
    elif nombre_extractor == "HSV":
        vectores_test = hsv_test
        index_name = "hsv.index"
    else:
        vectores_test = resnet18_test
        index_name = "resnet18.index"

    index_path = os.path.join(DB_PATH, index_name)
    indexer = faiss.read_index(index_path)

    resultados = []

    for i in range(len(vectores_test)):
        v = vectores_test[i].astype("float32").reshape(1, -1)

        faiss.normalize_L2(v)

        _, idx = indexer.search(v, top_k)

        etiquetas = labels_train[idx[0]]

        etiqueta_real = labels_test[i]

        aciertos = np.sum(etiquetas == etiqueta_real)

        resultados.append(aciertos / top_k)

    return float(np.mean(resultados))


def query_evaluator(indices_recuperados, top_k, query_filename):
    """
    Calcula:
      - clase real de la query (a partir del nombre: test-{clase}_n)
      - clase predicha (mayoría entre los vecinos top_k)
      - precisión@k (porcentaje de vecinos con la clase real)

    indices_recuperados: array de índices devueltos por retrieve_image
    top_k: entero (k)
    query_filename: nombre del archivo subido (img_file.name)
    """

    # Nos quedamos con los primeros top_k vecinos
    k = min(top_k, len(indices_recuperados))
    idx_top = indices_recuperados[:k]

    # Etiquetas de esas imágenes de train
    etiquetas_top = labels_train[idx_top]

    # Clase predicha (mayoría entre vecinos) 
    clases_unicas, cuentas = np.unique(etiquetas_top, return_counts=True)
    pos_mejor = int(np.argmax(cuentas))
    etiqueta_pred = int(clases_unicas[pos_mejor])
    predicted_class = class_names[etiqueta_pred]

    # Clase real de la query a partir del nombre 
    base = os.path.splitext(os.path.basename(query_filename))[0]  
    query_class = "Unknown"
    precision = float("nan")

    if base.startswith("test-"):
        resto = base[len("test-"):]       
        pos = resto.rfind("_")
        if pos != -1:
            clase_str = resto[:pos]       
            query_class = clase_str

            if clase_str in class_names:
                etiqueta_real = class_names.index(clase_str)
                # precisión@k = vecinos con la clase real / k
                precision = float(np.sum(etiquetas_top == etiqueta_real)) / k

    return query_class, predicted_class, precision



def get_image_list():
    df = pd.read_csv(os.path.join(DB_PATH, DB_FILE))
    image_list = list(df.image.values)
    return image_list

def retrieve_image(img_query, feature_extractor, n_imgs=11):
    # seleccionamos extractor y archivo de índice correspondiente

    if (feature_extractor == 'ResNet18'):
        feature_vector = extract_cnn_features(img_query, resnet18)
        indexer = faiss.read_index(os.path.join(DB_PATH, 'resnet18.index'))

    elif (feature_extractor == 'EfficientNet B0'):
        feature_vector = extract_cnn_features(img_query, effnet)
        indexer = faiss.read_index(os.path.join(DB_PATH, 'effnet.index'))

    elif (feature_extractor == 'VGG16'):
        feature_vector = extract_cnn_features(img_query, vgg16)
        indexer = faiss.read_index(os.path.join(DB_PATH, 'vgg16.index'))

    elif (feature_extractor == 'HSV'):
        feature_vector = get_hsv_feature(img_query)
        indexer = faiss.read_index(os.path.join(DB_PATH, 'hsv.index'))

    elif (feature_extractor == 'HOG'):
        feature_vector = get_hog_feature(img_query)
        indexer = faiss.read_index(os.path.join(DB_PATH, 'hog.index'))


    vector = np.float32(feature_vector).reshape(1, -1)
    faiss.normalize_L2(vector)

    _, indices = indexer.search(vector, k=n_imgs)
    return indices[0]

def main():
    st.title('CBIR IMAGE SEARCH')
    
    col1, col2 = st.columns(2)

    with col1:
        st.header('QUERY')

        st.subheader('Choose feature extractor')
        option = st.selectbox('.', ('ResNet18', 'EfficientNet B0', 'VGG16', 'HSV', 'HOG'))

        st.subheader('Upload image')
        img_file = st.file_uploader(label='.', type=['png', 'jpg'])

        if img_file:
            img = Image.open(img_file)
            # Get a cropped image from the frontend
            cropped_img = st_cropper(img, realtime_update=True, box_color='#FF0004')
            
            # Manipulate cropped image at will
            st.write("Preview")
            _ = cropped_img.thumbnail((150,150))
            st.image(cropped_img)

        st.subheader("Precision % vs K for each extractor")

        ks = [1, 3, 5, 7, 9, 11]

        datos_grafica = {}

        extractores = ['ResNet18', 'EfficientNet-B0', 'VGG16', 'HSV', 'HOG']

        for extractor in extractores:
            precisiones_k = []
            for k in ks:
                prec = extractor_evaluator(extractor, top_k=k)
                precisiones_k.append(prec*100)  # en porcentaje
            datos_grafica[extractor] = precisiones_k

        df_chart = pd.DataFrame(datos_grafica, index=ks)
        df_chart.index.name = "K"

        st.line_chart(df_chart)


    with col2:
        st.header('RESULT')
        if img_file:
            st.markdown('**Retrieving .......**')
            start = time.time()

            retriev = retrieve_image(cropped_img, option, n_imgs=11)
            image_list = get_image_list()

            end = time.time()
            st.markdown('**Finish in ' + str(end - start) + ' seconds**')

            # Query Performance
            st.subheader("Query Performance")

            top_k_query = st.slider(
                "Top-K for query precision",
                min_value=1,
                max_value=11,      # porque recuperas 11 imágenes
                value=5,
                step=1,
                key="query_k"
            )

            query_class, predicted_class, prec_query = query_evaluator(
                retriev,
                top_k=top_k_query,
                query_filename=img_file.name
            )

            col_q1, col_q2, col_q3 = st.columns(3)
            with col_q1:
                st.write(f"Query Class = **{query_class}**")
            with col_q2:
                st.write(f"Predicted Class = **{predicted_class}**")
            with col_q3:
                if np.isnan(prec_query):
                    st.write(f"Precision@{top_k_query} = **N/A**")
                else:
                    st.write(f"Precision@{top_k_query} = **{prec_query * 100:.2f}%**")
            

            col3, col4 = st.columns(2)

            with col3:
                image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[0]]))
                st.image(image, use_column_width = 'always')

            with col4:
                image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[1]]))
                st.image(image, use_column_width = 'always')

            col5, col6, col7 = st.columns(3)

            with col5:
                for u in range(2, 11, 3):
                    image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[u]]))
                    st.image(image, use_column_width = 'always')

            with col6:
                for u in range(3, 11, 3):
                    image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[u]]))
                    st.image(image, use_column_width = 'always')

            with col7:
                for u in range(4, 11, 3):
                    image = Image.open(os.path.join(IMAGES_PATH, image_list[retriev[u]]))
                    st.image(image, use_column_width = 'always')
            

            #   Global extractor performace (Tabla Comparativa)
            st.subheader("Global Extractor Performance (Test Set)")
                
            resultados_globales = []

            for extractor in extractores:
                precision_global = extractor_evaluator(extractor, top_k=top_k_query)
                resultados_globales.append({
                    "Extractor": extractor,
                    f"Precision@{top_k_query}": f"{precision_global:.3f}"
                })

            # Graficar 
            df_resultados = pd.DataFrame(resultados_globales)
            st.table(df_resultados)



if __name__ == '__main__':
    main()