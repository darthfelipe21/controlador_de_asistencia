import cv2
import face_recognition as fr
import os
import numpy as np
from datetime import datetime

# Crear base de datos
ruta = 'Empleados'
mis_imagenes = []
nombres_empleados = []
lista_empleados = os.listdir(ruta)

for nombre in lista_empleados:
    imagen_actual = cv2.imread(f'{ruta}/{nombre}')
    mis_imagenes.append(imagen_actual)
    nombres_empleados.append(os.path.splitext(nombre)[0])

# Codificar imagenes
def codificar(imagenes):
    # Crear lista nueva
    lista_codificada = []

    # Pasar todas las imagenes a RGB
    for imagen in imagenes:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

        # Codificar
        codificado = fr.face_encodings(imagen)[0]

        # Agregar a la lista
        lista_codificada.append(codificado)

    return lista_codificada


# Registrar los ingresos
def registro_ingresos(persona):
    f = open('registros.csv', 'r+')
    lista_datos = f.readline()
    nombres_registros = []
    for linea in lista_datos:
        entrada = linea.split(',')
        nombres_registros.append(entrada[0])
    if persona not in nombres_registros:
        ahora = datetime.now()
        string_ahora = ahora.strftime('%H:%M:%S')
        f.writelines(f'\n{persona}, {string_ahora}')


lista_empleados_codificada = codificar(mis_imagenes)


# Tomar imagen de camara web
camara = cv2.VideoCapture(0)

# Leer la imagen de la camara
captura, imagen = camara.read()

if not captura:
    print("No se ha podido tomar la captura")
else:
    # Reconocer cara en captura
    cara_captura = fr.face_locations(imagen)

    # Codificar la cara captura
    cara_captura_codificada = fr.face_encodings(imagen, cara_captura)

    # Buscar coincidencias
    for caracodif, caraubic in zip(cara_captura_codificada, cara_captura):
        coincidencias = fr.compare_faces(lista_empleados_codificada, caracodif)
        distancias = fr.face_distance(lista_empleados_codificada, caracodif)
        print(distancias)

        indice_coincidencia = np.argmin(distancias)

        # Mostrar coincidencia si las hay
        if distancias[indice_coincidencia] > 0.6:
            print("No coincide con ninguno de nuestros empelados")
        else:
            # Buscar nombre del empleado de coincidencia
            nombre = nombres_empleados[indice_coincidencia]

            y1, x2, y2, x1 = caraubic
            cv2.rectangle(imagen, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(imagen, (x1, y2 - 35, (x2 - x1), 35), (0, 255, 0), cv2.FILLED)
            cv2.putText(imagen, nombre, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            registro_ingresos(nombre)

            # Mostrar imagen obtenida
            cv2.imshow('Imagen capturada', imagen)

            # Mantener ventana abierta
            cv2.waitKey(0)
            print(f"Bienvenido {nombre}!!!")