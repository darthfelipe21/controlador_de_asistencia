import cv2
import face_recognition as fr

# Cargar imagenes
foto_control = fr.load_image_file("face_images/FotoA.jpg")
foto_prueba = fr.load_image_file("face_images/FotoB.jpg")

# Pasar imagnes a RGB para que puedan ser procesadas por el sistema
foto_control = cv2.cvtColor(foto_control, cv2.COLOR_BGR2RGB)
foto_prueba = cv2.cvtColor(foto_prueba, cv2.COLOR_BGR2RGB)

# Localizar cara control
lugar_cara_A = fr.face_locations(foto_control)[0]
cara_codificada_A = fr.face_encodings(foto_control)[0]

# Localizador para control
lugar_cara_B = fr.face_locations(foto_prueba)[0]
cara_codificada_B = fr.face_encodings(foto_prueba)[0]

# print(lugar_cara_A) mostraria una tupla de 4 numeros que representan arriba derecha abajo izquierda

# Mostrar rectangulos
cv2.rectangle(foto_control,
              (lugar_cara_A[3], lugar_cara_A[0]),
              (lugar_cara_A[1], lugar_cara_A[2]),
              (0, 255, 0),
              2)

cv2.rectangle(foto_prueba,
              (lugar_cara_B[3], lugar_cara_B[0]),
              (lugar_cara_B[1], lugar_cara_B[2]),
              (0, 255, 0),
              2)

# Realizar comparacion
resultado = fr.compare_faces([cara_codificada_A], cara_codificada_B, 0.5) # La tolerancia ajusta la distancia por defecto es 0.6
#print(resultado)

# Medida de la distancia, es cuan proximos o parecidos son los rostros entre mas bajo mas parecidos
distancia = fr.face_distance([cara_codificada_A], cara_codificada_B)
#print(distancia)

# Mostrar texto
cv2.putText(foto_prueba,
            f'{resultado} {distancia.round(2)}',
            (50,50),
            cv2.FONT_HERSHEY_COMPLEX,
            1,
            (0,255,0),
            2)

# Mostrar imagenes
cv2.imshow('Foto Control', foto_control)
cv2.imshow('Foto Prueba', foto_prueba)

# Mantener programa abierto
cv2.waitKey(0)


