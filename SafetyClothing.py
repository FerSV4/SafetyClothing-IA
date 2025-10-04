import cv2
from ultralytics import YOLO
import os
import numpy as np

MODEL_PATH = "C:/Users/ASUS/Documents/Works/S5/IA/ProyectoRedes/Redes/best.pt"

REQUIRED_PPE_CLASSES = {"Hardhat", "Mask", "Safety Vest"}

CONFIDENCE_THRESHOLD = 0.5  # Umbral de confianza para considerar una detección válida

# --- Inicialización del Modelo y Cámara ---
try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"El archivo del modelo no se encontró en: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    CLASS_NAMES = model.names
    print(f"Modelo cargado desde: {MODEL_PATH}")
    print(f"Clases disponibles en el modelo: {CLASS_NAMES}")

    for req_class in REQUIRED_PPE_CLASSES:
        if req_class not in CLASS_NAMES.values():
            print(f"ADVERTENCIA IMPORTANTE: La clase requerida '{req_class}' NO está en los nombres de clase del modelo ({list(CLASS_NAMES.values())}).")
            print("Verifica la variable 'REQUIRED_PPE_CLASSES' y el archivo .yaml con el que entrenaste tu modelo.")

except Exception as e:
    print(f"Error al cargar el modelo YOLO: {e}")
    exit()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: No se pudo abrir la cámara web. Verifica que esté conectada y no esté en uso por otra aplicación.")
    exit()

ret, frame_test = cap.read()
if not ret:
    print("No se pudo leer un frame inicial de la cámara para obtener dimensiones.")
    exit()
frame_height, frame_width = frame_test.shape[:2]

# --- Definición de Áreas para el Diseño ---
PANEL_HEIGHT_STATUS = 80  
PANEL_HEIGHT_INFO = 60   
TOTAL_EXTRA_HEIGHT = PANEL_HEIGHT_STATUS + PANEL_HEIGHT_INFO


canvas_height = frame_height + TOTAL_EXTRA_HEIGHT
canvas_width = frame_width

# Colores
COLOR_FONDO_PANEL = (40, 40, 40) 
COLOR_TEXTO_INFO = (230, 230, 230) 

print("Presiona 'q' para salir de la detección en tiempo real.")

# --- Bucle Principal de Detección ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame de la cámara. Terminando.")
        break

    results = model(frame, verbose=False)
    detected_ppe_in_frame = set()

    if results and results[0].boxes:
        for box in results[0].boxes:
            confidence = float(box.conf[0])
            if confidence >= CONFIDENCE_THRESHOLD:
                class_id = int(box.cls[0])
                class_name = CLASS_NAMES.get(class_id, "ClaseDesconocida")
                detected_ppe_in_frame.add(class_name)

    annotated_frame = results[0].plot()

    canvas = np.full((canvas_height, canvas_width, 3), COLOR_FONDO_PANEL, dtype=np.uint8)

    canvas[0:frame_height, 0:frame_width] = annotated_frame

    # --- Lógica y Visualización del Estado de Acceso ---
    missing_ppe = REQUIRED_PPE_CLASSES - detected_ppe_in_frame
    access_status_text = ""
    panel_status_color = (0,0,0)
    text_status_color = (255,255,255) 

    if not missing_ppe:
        access_status_text = "ACCESO PERMITIDO"
        panel_status_color = (0, 180, 0)  
        text_status_color = (255, 255, 255) 
    else:
        access_status_text = "ACCESO DENEGADO"
        panel_status_color = (0, 0, 180)  
        text_status_color = (255, 255, 255) 

    # Dibujar el panel de estado de acceso
    cv2.rectangle(canvas, (0, frame_height), (canvas_width, frame_height + PANEL_HEIGHT_STATUS), panel_status_color, -1)
    
    # Calcular el tamaño del texto para centrarlo
    text_size_status, _ = cv2.getTextSize(access_status_text, cv2.FONT_HERSHEY_TRIPLEX, 1.2, 3)
    text_x_status = (canvas_width - text_size_status[0]) // 2
    text_y_status = frame_height + (PANEL_HEIGHT_STATUS + text_size_status[1]) // 2
    cv2.putText(canvas, access_status_text, (text_x_status, text_y_status), cv2.FONT_HERSHEY_TRIPLEX, 1.2, text_status_color, 3, cv2.LINE_AA)

    y_offset_info_panel = frame_height + PANEL_HEIGHT_STATUS 

    cv2.rectangle(canvas, (0, y_offset_info_panel), (canvas_width, y_offset_info_panel + PANEL_HEIGHT_INFO), COLOR_FONDO_PANEL, -1) # Fondo gris oscuro
    
    info_text = ""
    if not missing_ppe:
        info_text = f"EPP Requerido Completo: {', '.join(sorted(list(REQUIRED_PPE_CLASSES)))}"
    else:
        info_text = f"Falta EPP: {', '.join(sorted(list(missing_ppe)))}"
    
    text_size_info, _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    text_y_info = y_offset_info_panel + (PANEL_HEIGHT_INFO + text_size_info[1]) // 2
    cv2.putText(canvas, info_text, (10, text_y_info), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXTO_INFO, 1, cv2.LINE_AA)


    cv2.imshow("Sistema de Verificacion de EPP", canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Saliendo de la aplicación...")
        break

cap.release()
cv2.destroyAllWindows()