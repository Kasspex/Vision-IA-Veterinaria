import numpy as np
from datetime import datetime
import time
import cv2
import os
import csv
from collections import deque
import threading
import queue
import requests
import customtkinter
from PIL import Image

TELEGRAM_BOT_TOKEN = "8715990396:AAFe30gEjSTLS41cTPKj0IwiZULmkA8cPkY"
TELEGRAM_CHAT_ID = "2139689846"


MODO_AUSENTE = False
TARGET_CLASS_ID = 8 
DEBUG_FORCE_ALERTA = False

def enviar_alerta_telegram(mensaje):
    """
    Envía una notificación push a un chat de Telegram.
    Se ejecuta en un hilo secundario para evitar congelar el bucle principal.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARNING] Credenciales de Telegram no configuradas. Saltando alerta.")
        return
        
    def _send():
        try:
            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            payload = {
                "chat_id": TELEGRAM_CHAT_ID,
                "text": mensaje
            }
            response = requests.post(url, json=payload, timeout=5)
            if response.status_code == 200:
                print(f"[INFO] Alerta de Telegram enviada exitosamente: '{mensaje}'")
            else:
                print(f"[ERROR] Error al enviar alerta de Telegram ({response.status_code}): {response.text}")
        except Exception as e:
            print(f"[ERROR] Excepción al enviar alerta por Telegram: {e}")
            
    # Ejecutar el envío en un hilo daemon secundario para no bloquear el flujo de procesamiento
    threading.Thread(target=_send, daemon=True).start()


class FallbackPetClassifier:
    """
    Clasificador heurístico de movimiento de mascotas basado en flujo óptico.
    
    Clases:
    0: Reposo
    1: Movimiento Normal
    2: Temblor (cambios rápidos de dirección en vectores cortos)
    3: Posible Arcada/Vómito (movimiento oscilatorio vertical fuerte por > 1.5s)
    """
    def predict(self, tracker):
        # Si no hay suficiente historial, asumimos reposo por defecto para evitar alertas falsas durante la inicialización
        if len(tracker.mean_mag_history) < 10:
            return 0
            
        # 1. Clase 0: Reposo
        # Filtro de Umbral de Reposo (Hysteresis): si la magnitud promedio es menor a 0.25
        # o el porcentaje de cambio de fondo (motion_score) es despreciable, forzamos Clase 0.
        mean_magnitude = np.mean(tracker.mean_mag_history)
        mean_motion = np.mean(tracker.motion_score_history) if len(tracker.motion_score_history) > 0 else 0.0
        
        if mean_magnitude < 0.25 or mean_motion < 0.06:
            return 0
            
        # 2. Clase 3: Posible Arcada/Vómito
        # Con salto de frames (Frame Skipping), el historial se actualiza 3 veces más lento.
        # Para analizar un intervalo de 1.5s (aprox 45 frames de video), tomamos los últimos 15 frames procesados.
        v_window = list(tracker.avg_v_history)[-15:]
        abs_v_window = list(tracker.mean_abs_v_history)[-15:]
        abs_u_window = list(tracker.mean_abs_u_history)[-15:]
        
        # Implementación de Deadband (Zona Muerta): si la velocidad vertical es menor que el suelo de ruido,
        # no entra en el conteo de cruces por cero para evitar detectar falsas oscilaciones por ruido digital.
        DEADBAND_THRESHOLD = 0.15
        v_filtered = [v for v in v_window if abs(v) > DEADBAND_THRESHOLD]
        zero_crossings_y = sum(1 for i in range(len(v_filtered) - 1) if v_filtered[i] * v_filtered[i+1] < 0)
        
        # Promedio de movimiento absoluto en X e Y
        mean_abs_v = np.mean(abs_v_window) if len(abs_v_window) > 0 else 0.0
        mean_abs_u = np.mean(abs_u_window) if len(abs_u_window) > 0 else 0.0
        
        # Impresión de variables para debug
        print(f"DEBUG: V_Avg={mean_abs_v}, Crossings={zero_crossings_y}")
        
        # Heurística de Arcada Relajada:
        # - El movimiento vertical promedio neto debe oscilar (>= 3 cruces por cero en la ventana de 1.5s)
        # - Se elimina la condición de verticalidad (mean_abs_v > 1.2 * mean_abs_u)
        # - Movimiento vertical absoluto promedio fuerte (> 0.3 píxeles por frame)
        is_oscillating_y = (zero_crossings_y >= 3) and (mean_abs_v > 0.3)
        
        if is_oscillating_y:
            tracker.vomit_frames_count += 1
        else:
            tracker.vomit_frames_count = max(0, tracker.vomit_frames_count - 1)
            
        # Confirmación estadística: magnitud promedio acumulada en los últimos 5 frames 
        # debe superar el umbral mínimo (ej: 0.25 píxeles) para validar el movimiento real del gato.
        mean_mag_recent = np.mean(list(tracker.mean_mag_history)[-5:]) if len(tracker.mean_mag_history) > 0 else 0.0
        is_confirmed = mean_mag_recent > 0.25
        
        # Durabilidad: la oscilación vertical debe mantenerse y estar confirmada estadísticamente
        if tracker.vomit_frames_count >= 5 and is_confirmed:
            return 3
            
        # 3. Clase 2: Temblor
        # Obtenemos ventanas de los últimos 30 frames (aprox 1.0 segundo)
        u_window_30 = list(tracker.avg_u_history)[-30:]
        v_window_30 = list(tracker.avg_v_history)[-30:]
        mag_window_30 = list(tracker.mean_mag_history)[-30:]
        
        mean_mag_30 = np.mean(mag_window_30)
        # Vectores cortos: movimiento leve pero detectable, no en reposo (ej. entre 0.15 y 1.2 píxeles)
        is_short_vector = (0.15 <= mean_mag_30 <= 1.2)
        
        # Filtramos ruido de velocidades en X e Y para contar cruces por cero de alta frecuencia
        u_filtered_30 = [u for u in u_window_30 if abs(u) > 0.05]
        v_filtered_30 = [v for v in v_window_30 if abs(v) > 0.05]
        
        zero_crossings_u = sum(1 for i in range(len(u_filtered_30) - 1) if u_filtered_30[i] * u_filtered_30[i+1] < 0)
        zero_crossings_v = sum(1 for i in range(len(v_filtered_30) - 1) if v_filtered_30[i] * v_filtered_30[i+1] < 0)
        total_crossings = zero_crossings_u + zero_crossings_v
        
        # Heurística de Temblor:
        # - Cambios rápidos de dirección en ambos ejes (alta frecuencia, >= 8 cruces en la ventana de 1.0s)
        # - Ocurre sobre vectores de flujo cortos (magnitud promedio entre 0.15 y 1.2)
        if is_short_vector and (total_crossings >= 8):
            return 2
            
        # 4. Clase 1: Movimiento Normal (si no se cumplen las anteriores)
        return 1


class PetTracker:
    def __init__(self, class_id, label):
        self.class_id = class_id
        self.label = label
        self.tracker = None
        self.bbox = None  # Formato (startX, startY, w, h)
        self.is_tracking = False
        
        # Sustractor de fondo MOG2 local para la ROI (REQ-NF-02)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=25, detectShadows=False)
        
        # Historiales para análisis de movimiento y flujo óptico
        self.motion_score_history = deque(maxlen=15)
        self.avg_u_history = deque(maxlen=60)
        self.avg_v_history = deque(maxlen=60)
        self.mean_abs_u_history = deque(maxlen=60)
        self.mean_abs_v_history = deque(maxlen=60)
        self.mean_mag_history = deque(maxlen=60)
        
        # Estado de alertas y detección de anomalías
        self.anomaly_start_time = None
        self.anomaly_logged = False
        self.missed_frames = 0
        self.missed_detections = 0
        self.confidence = 1.0
        
        # Contador acumulador de frames de oscilación vertical
        self.vomit_frames_count = 0
        
        # Optimización Edge Computing: salto de frames y memoria de estados
        self.process_counter = 0
        self.last_prediction = 1  # Por defecto movimiento normal (Clase 1)
        self.last_pred_label = "Sin datos"
        
    def reset(self):
        self.tracker = None
        self.bbox = None
        self.is_tracking = False
        self.vomit_frames_count = 0
        self.anomaly_start_time = None
        self.anomaly_logged = False
        self.missed_frames = 0
        self.missed_detections = 0
        self.confidence = 1.0
        
        # Limpiar historiales para evitar contaminación de movimiento previo en reinicios del tracker
        self.motion_score_history.clear()
        self.avg_u_history.clear()
        self.avg_v_history.clear()
        self.mean_abs_u_history.clear()
        self.mean_abs_v_history.clear()
        self.mean_mag_history.clear()
        
        # Reiniciar contadores de salto de frames
        self.process_counter = 0
        self.last_prediction = 1
        self.last_pred_label = "Sin datos"


def calcular_iou(boxA, boxB):
    """Calcula la intersección sobre la unión (IoU) entre dos bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    if boxAArea + boxBArea - interArea == 0:
        return 0.0
    return interArea / float(boxAArea + boxBArea - interArea)


def process_pet(tracker, frame, gray, prev_gray, box, confidence=None):
    global ct, v_thres_H, v_thres_C, v_thres_D, DEBUG_FORCE_ALERTA, TARGET_CLASS_ID
    (startX, startY, endX, endY) = box
    (h, w) = frame.shape[:2]
    
    # Gestionar la persistencia de la confianza del detector
    if confidence is not None:
        tracker.confidence = confidence
    else:
        confidence = tracker.confidence
        
    # Inicializar predicciones por defecto para evitar UnboundLocalError si prev_gray es None (ej. en el primer frame de un video)
    prediction = tracker.last_prediction
    pred_label = tracker.last_pred_label
    
    # Asegurar límites del bounding box dentro de las dimensiones de la imagen
    sX, sY = max(0, startX), max(0, startY)
    eX, eY = min(w, endX), min(h, endY)
    
    # OPT-F-01: Incrementar el contador de frames procesados para el salto de frames (Frame Skipping)
    tracker.process_counter += 1
    
    # Si es el primer frame o se cumple el intervalo de procesamiento (cada 3 frames)
    # Ejecutamos la lógica de visión pesada (Farneback, MOG2, clasificación).
    # En caso contrario, reutilizamos la última predicción conocida para mantener los FPS altos.
    debe_procesar = (tracker.process_counter % 3 == 0) or (tracker.last_pred_label == "Sin datos")
    
    if debe_procesar and eX > sX and eY > sY:
        roi_curr = gray[sY:eY, sX:eX]
        
        # OPT-F-02: Reducir resolución del ROI a 100x100 para disminuir la carga computacional drásticamente
        # antes de aplicar la sustracción de fondo y el flujo óptico denso.
        roi_curr_resized = cv2.resize(roi_curr, (100, 100), interpolation=cv2.INTER_LINEAR)
        
        # REQ-NF-02 / OPT: Aplicar sustractor de fondo MOG2 sobre el ROI optimizado (100x100)
        fg_mask = tracker.bg_subtractor.apply(roi_curr_resized)
        motion_score = float(np.sum(fg_mask == 255)) / fg_mask.size if fg_mask.size > 0 else 0.0
        
        # Guardar en el historial de motion score para hist_mean e hist_std (ML Model compatibility)
        tracker.motion_score_history.append(motion_score)
        hist_mean = float(np.mean(tracker.motion_score_history))
        hist_std = float(np.std(tracker.motion_score_history)) if len(tracker.motion_score_history) > 1 else 0.0
        
        # Calcular mean_intensity usando absdiff para consistencia del modelo ML
        if prev_gray is not None:
            roi_prev = prev_gray[sY:eY, sX:eX]
            
            # OPT-F-02: También redimensionamos el ROI previo a 100x100
            roi_prev_resized = cv2.resize(roi_prev, (100, 100), interpolation=cv2.INTER_LINEAR)
            
            diff = cv2.absdiff(roi_curr_resized, roi_prev_resized)
            mean_intensity = float(np.mean(diff))
            
            # REQ-F-02 / OPT: Calcular Dense Optical Flow (Farneback) sobre los ROIs reducidos (100x100)
            # OPT-F-03: Optimización de parámetros para menor coste de CPU:
            # - levels = 2 (de 3)
            # - iterations = 2 (de 3)
            # - winsize = 13 (de 15)
            flow = cv2.calcOpticalFlowFarneback(
                roi_prev_resized, 
                roi_curr_resized, 
                flow=None, 
                pyr_scale=0.5, 
                levels=2, 
                winsize=13, 
                iterations=2, 
                poly_n=5, 
                poly_sigma=1.2, 
                flags=0
            )
            
            # Calcular magnitud y vectores de dirección
            magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            
            # Filtro de ruido: consideramos solo píxeles con movimiento neto > 0.5 píxeles
            mag_noise_thresh = 0.5
            active_mask = magnitude > mag_noise_thresh
            
            if np.any(active_mask):
                flow_x_active = flow[active_mask, 0]
                flow_y_active = flow[active_mask, 1]
                
                avg_u = float(np.mean(flow_x_active))
                avg_v = float(np.mean(flow_y_active))
                mean_abs_u = float(np.mean(np.abs(flow_x_active)))
                mean_abs_v = float(np.mean(np.abs(flow_y_active)))
                mean_magnitude = float(np.mean(magnitude[active_mask]))
            else:
                avg_u = 0.0
                avg_v = 0.0
                mean_abs_u = 0.0
                mean_abs_v = 0.0
                mean_magnitude = 0.0
                
            # Almacenar en el historial de flujo óptico de la mascota
            tracker.avg_u_history.append(avg_u)
            tracker.avg_v_history.append(avg_v)
            tracker.mean_abs_u_history.append(mean_abs_u)
            tracker.mean_abs_v_history.append(mean_abs_v)
            tracker.mean_mag_history.append(mean_magnitude)
            
            # Clasificación: Heurística / Modelo ML
            if isinstance(ml_model, FallbackPetClassifier):
                prediction = int(ml_model.predict(tracker))
            else:
                # Si el modelo ML está cargado, lo usamos para el predict estándar
                features = np.array([[motion_score, mean_intensity, hist_mean, hist_std]])
                prediction = int(ml_model.predict(features)[0])
                
                # Sin embargo, sobreescribimos con Clase 3 (Vómito) si la heurística lo detecta
                temp_classifier = FallbackPetClassifier()
                heuristic_pred = temp_classifier.predict(tracker)
                if heuristic_pred == 3:
                    prediction = 3
                    
            # Modo Debug/Forzado: Si DEBUG_FORCE_ALERTA es True, siempre clasifica como Clase 3 si coincide el ID de clase
            if DEBUG_FORCE_ALERTA and tracker.class_id == TARGET_CLASS_ID:
                prediction = 3
            
            labels_map = {
                0: "Reposo", 
                1: "Movimiento Normal", 
                2: "Temblor", 
                3: "Posible Arcada/Vómito"
            }
            pred_label = labels_map.get(prediction, "Desconocido")
            
            # Guardar en memoria caché para los frames descartados por Frame Skipping
            tracker.last_prediction = prediction
            tracker.last_pred_label = pred_label
            
            # Gestión de alertas e incidencias (Clase 2 y 3 son anomalías)
            if prediction in [2, 3]:
                if tracker.anomaly_start_time is None:
                    tracker.anomaly_start_time = time.time()
                tracker.missed_frames = 0
                elapsed = time.time() - tracker.anomaly_start_time
                
                # Si es Clase 3 (Vómito/Arcada), registramos de inmediato porque ya superó los 1.5s internamente
                if prediction == 3 and not tracker.anomaly_logged:
                    registrar_incidencia(tracker.label)
                    tracker.anomaly_logged = True
                    if MODO_AUSENTE:
                        enviar_alerta_telegram(f"🚨 [ALERTA MONITOREO] Posible Arcada/Vómito detectada en {tracker.label}!")
                # Si es Clase 2 (Temblor), registramos tras el umbral sostenido de 2.0s
                elif prediction == 2 and elapsed >= ANOMALY_DURATION_THRESHOLD and not tracker.anomaly_logged:
                    registrar_incidencia(tracker.label)
                    tracker.anomaly_logged = True
                    if MODO_AUSENTE:
                        enviar_alerta_telegram(f"🚨 [ALERTA MONITOREO] Temblor/Anomalía detectada en {tracker.label}!")
            else:
                if tracker.anomaly_start_time is not None:
                    tracker.missed_frames += 1
                    if tracker.missed_frames > MAX_MISSED_FRAMES:
                        tracker.anomaly_start_time = None
                        tracker.anomaly_logged = False
                        tracker.missed_frames = 0
                        
    else:
        # Si saltamos el procesamiento de este frame, usamos las predicciones cacheadas
        prediction = tracker.last_prediction
        pred_label = tracker.last_pred_label

    # DIBUJO DE INTERFAZ: La bounding box y la etiqueta se renderizan en TODOS los frames
    # para garantizar una respuesta visual fluida a 30 FPS en la interfaz gráfica
    label = "{}: {} ({:.2f}%)".format(tracker.label, pred_label, confidence * 100)
    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
    y = startY - 15 if startY - 15 > 15 else startY + 15
    cv2.putText(frame, label, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Simular la lógica de detección e incremento de contadores originales
    print("Motion Detected")
    ct += 1
    if tracker.class_id == 8:
        if ct >= v_thres_C:
            print("Animal Cat Motion Detected")
            ct = 0
            v_thres_H = 5
            v_thres_C = 150
            v_thres_D = 5
    elif tracker.class_id == 12:
        if ct >= v_thres_D:
            print("Animal dog Motion Detected")
            ct = 0
            v_thres_H = 5
            v_thres_C = 5
            v_thres_D = 150


def registrar_incidencia(clase_mascota):
    filename = "reporte_incidencias.csv"
    file_exists = os.path.isfile(filename)
    
    ahora = datetime.now()
    fecha = ahora.strftime("%Y-%m-%d")
    hora = ahora.strftime("%H:%M:%S")
    tipo_alerta = f"Temblor/Anomalia detectada en {clase_mascota}"
    
    try:
        with open(filename, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists or os.stat(filename).st_size == 0:
                writer.writerow(["Fecha", "Hora_Inicio", "Tipo_Alerta"])
            writer.writerow([fecha, hora, tipo_alerta])
        print(f"[ALERT] Incidencia guardada en {filename} para {clase_mascota}")
    except Exception as e:
        print(f"[ERROR] No se pudo guardar el reporte en CSV: {e}")

# initialize the list of class labels MobileNet SSD was trained to
# load our serialized model from disk
print("[INFO] loading model...")
net = cv2.dnn.readNetFromCaffe("deploy.prototxt.txt", "deploy.caffemodel")
conf=0.5

# Intentar cargar el modelo de Machine Learning
print("[INFO] Loading Machine Learning model...")
model_path = "pet_motion_model.pkl"
try:
    import joblib
    if os.path.exists(model_path):
        ml_model = joblib.load(model_path)
        print(f"[INFO] Loaded scikit-learn model successfully from '{model_path}'")
    else:
        print(f"[WARNING] Model file '{model_path}' not found. Using Rule-Based Fallback Classifier.")
        ml_model = FallbackPetClassifier()
except Exception as e:
    print(f"[WARNING] Error loading model: {e}. Using Rule-Based Fallback Classifier.")
    ml_model = FallbackPetClassifier()

# Variables para el análisis de movimiento en ROIs
prev_gray = None
MAX_MISSED_FRAMES = 10  # Tolerancia de fotogramas perdidos/no anómalos antes de reiniciar el temporizador
ANOMALY_DURATION_THRESHOLD = 2.0  # Duración sostenida en segundos para registrar alerta

# Instanciamos los manejadores unificados para Gatos (8) y Perros (12)
pet_trackers = {
    8: PetTracker(8, "Gato"),
    12: PetTracker(12, "Perro")
}
active_tracker = None  # Guardará el PetTracker que esté siendo rastreado activamente

# Variables globales originales de umbrales y contadores
ct = 0
v_thres_H = 5
v_thres_C = 5
v_thres_D = 5

class PetMonitorApp(customtkinter.CTk):
    """
    Aplicación de Monitoreo de Mascotas con Interfaz Gráfica Moderna (CustomTkinter).
    
    MANEJO DE HILOS Y CONCURRENCIA PARA EVITAR EL BLOQUEO DE LA INTERFAZ:
    - Hilo Principal (GUI Thread):
      * Ejecuta el bucle 'mainloop()' de customtkinter y responde a la interacción del usuario.
      * Contiene un actualizador periódico mediante 'self.after(15, self.update_video_feed)' que consulta 
        una cola de frames 'self.frame_queue' de forma no bloqueante (get_nowait).
      * Actualiza periódicamente el visor de logs leyendo 'reporte_incidencias.csv' cada 1000 ms.
    
    - Hilo Secundario (Worker Thread - camera_worker):
      * Se inicia en segundo plano al pulsar 'Iniciar Cámara'.
      * Lee frames continuamente de OpenCV sin congelar la ventana.
      * Procesa la detección y rastreo (MobileNet SSD, Tracking CSRT, Flujo Óptico y MOG2).
      * Envía cada frame procesado a la cola de comunicación ('self.frame_queue') para que sea pintado por el hilo principal.
      * Al detener la cámara, finaliza de forma segura liberando el recurso de cámara física.
    """
    def __init__(self):
        super().__init__()
        
        # Configurar ventana principal
        self.title("Sistema de Monitoreo de Mascotas - Local & Seguro")
        self.geometry("1050x700")
        customtkinter.set_appearance_mode("dark")
        customtkinter.set_default_color_theme("blue")
        
        # Layout de 2 columnas
        # Columna 0 (Panel de control): ancho mínimo de 320 px, fija
        # Columna 1 (Monitor de video y Logs): redimensionable/expandible
        self.grid_columnconfigure(0, weight=0, minsize=320)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # Hilos, Colas y Estado de la Cámara
        self.camera_running = False
        self.camera_thread = None
        self.frame_queue = queue.Queue(maxsize=1)  # Mantener solo el frame más reciente para evitar latencia
        
        # --- COLUMNA IZQUIERDA: Panel de Control ---
        self.control_panel = customtkinter.CTkFrame(self, corner_radius=10, width=300)
        self.control_panel.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        
        # Título
        self.lbl_panel_title = customtkinter.CTkLabel(
            self.control_panel, 
            text="Panel de Control", 
            font=customtkinter.CTkFont(family="Inter", size=20, weight="bold")
        )
        self.lbl_panel_title.pack(padx=20, pady=25)
        
        # Botón de Cámara (Grande)
        self.btn_camera = customtkinter.CTkButton(
            self.control_panel, 
            text="Iniciar Cámara", 
            font=customtkinter.CTkFont(family="Inter", size=14, weight="bold"),
            height=45,
            command=self.toggle_camera
        )
        self.btn_camera.pack(padx=20, pady=15, fill="x")
        
        # Menú Desplegable: Perfil de Mascota
        self.lbl_profile = customtkinter.CTkLabel(
            self.control_panel, 
            text="Perfil de Mascota:", 
            font=customtkinter.CTkFont(family="Inter", size=12, weight="bold")
        )
        self.lbl_profile.pack(padx=20, pady=(20, 5), anchor="w")
        
        self.menu_profile = customtkinter.CTkOptionMenu(
            self.control_panel,
            values=["Tomás (Gato)", "Pacho (Gato)", "Pincher (Perro)"],
            font=customtkinter.CTkFont(family="Inter", size=12),
            command=self.on_profile_change
        )
        self.menu_profile.pack(padx=20, pady=5, fill="x")
        
        # Menú Desplegable: Selección de Cámara
        self.lbl_camera = customtkinter.CTkLabel(
            self.control_panel, 
            text="Seleccionar Cámara:", 
            font=customtkinter.CTkFont(family="Inter", size=12, weight="bold")
        )
        self.lbl_camera.pack(padx=20, pady=(15, 5), anchor="w")
        
        self.menu_camera = customtkinter.CTkOptionMenu(
            self.control_panel,
            values=["Cámara 0", "Cámara 1", "Cámara 2", "Cámara 3"],
            font=customtkinter.CTkFont(family="Inter", size=12),
            command=self.on_camera_change
        )
        self.menu_camera.pack(padx=20, pady=5, fill="x")
        self.menu_camera.set("Cámara 1")
        self.camera_index = 1
        
        # Botón para cargar archivo de video local
        self.btn_select_video = customtkinter.CTkButton(
            self.control_panel,
            text="Seleccionar Video local...",
            font=customtkinter.CTkFont(family="Inter", size=12),
            fg_color="#34495E",
            hover_color="#2C3E50",
            command=self.select_video_file
        )
        self.btn_select_video.pack(padx=20, pady=5, fill="x")
        
        # Switch: Modo Clínica vs Modo Ausente
        self.lbl_mode = customtkinter.CTkLabel(
            self.control_panel, 
            text="Modo de Operación:", 
            font=customtkinter.CTkFont(family="Inter", size=12, weight="bold")
        )
        self.lbl_mode.pack(padx=20, pady=(25, 5), anchor="w")
        
        self.switch_mode = customtkinter.CTkSwitch(
            self.control_panel,
            text="Modo Ausente (Telegram)",
            font=customtkinter.CTkFont(family="Inter", size=12),
            command=self.on_mode_change
        )
        self.switch_mode.pack(padx=20, pady=10, anchor="w")
        
        # --- COLUMNA DERECHA: Monitor y Consola de Logs ---
        self.visual_panel = customtkinter.CTkFrame(self, corner_radius=10)
        self.visual_panel.grid(row=0, column=1, padx=15, pady=15, sticky="nsew")
        self.visual_panel.grid_columnconfigure(0, weight=1)
        self.visual_panel.grid_rowconfigure(0, weight=3)  # Monitor (Vídeo)
        self.visual_panel.grid_rowconfigure(1, weight=1)  # Logs (Historial)
        
        # Monitor de Video (CTkLabel)
        self.video_label = customtkinter.CTkLabel(
            self.visual_panel, 
            text="Cámara Apagada - Inicie Cámara para Monitorear", 
            font=customtkinter.CTkFont(family="Inter", size=16),
            fg_color="#1E1E1E",
            corner_radius=8
        )
        self.video_label.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        
        # Consola de Incidencias en vivo (CTkTextbox)
        self.log_textbox = customtkinter.CTkTextbox(
            self.visual_panel, 
            font=customtkinter.CTkFont(family="Consolas", size=11),
            activate_scrollbars=True
        )
        self.log_textbox.grid(row=1, column=0, padx=15, pady=(0, 15), sticky="nsew")
        self.log_textbox.insert("1.0", "Consola en vivo de reporte de incidencias cargando...\n")
        self.log_textbox.configure(state="disabled")
        
        # Historial de tamaño de CSV de logs
        self.last_csv_size = 0
        
        # Arrancar despachadores periódicos en la GUI
        self.update_video_feed()
        self.update_logs()

    def toggle_camera(self):
        """Alterna el estado encendido/apagado del hilo de la cámara."""
        if not self.camera_running:
            self.camera_running = True
            self.btn_camera.configure(text="Detener Cámara", fg_color="#C0392B", hover_color="#922B21")
            
            # Limpiar frames huérfanos de la cola
            while not self.frame_queue.empty():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    break
            
            # Iniciar lectura asíncrona de video (hilo secundario)
            self.camera_thread = threading.Thread(target=self.camera_worker, daemon=True)
            self.camera_thread.start()
            print("[INFO] Hilo secundario de la cámara iniciado.")
        else:
            self.camera_running = False
            self.btn_camera.configure(text="Iniciar Cámara", fg_color=["#3B8ED0", "#1F6AA5"], hover_color=["#2F71A3", "#144870"])
            print("[INFO] Detención solicitada para el hilo de la cámara.")

    def on_profile_change(self, choice):
        """Se activa al cambiar la mascota elegida en el OptionMenu."""
        global TARGET_CLASS_ID, active_tracker
        if "Perro" in choice:
            TARGET_CLASS_ID = 12
            print("[INFO] Perfil cambiado a PERRO (ID 12).")
        else:
            TARGET_CLASS_ID = 8
            print("[INFO] Perfil cambiado a GATO (ID 8).")
            
        # Si estamos rastreando a otra mascota distinta, reiniciar para empezar a buscar la nueva clase
        if active_tracker is not None and active_tracker.class_id != TARGET_CLASS_ID:
            print("[INFO] Restableciendo el seguidor para buscar la clase correcta...")
            active_tracker.reset()
            active_tracker = None

    def on_camera_change(self, choice):
        """Cambia el índice de la cámara seleccionada por el usuario."""
        try:
            # Extrae el número del string (ej. "Cámara 0" -> 0)
            idx = int(choice.split(" ")[-1])
            self.camera_index = idx
            print(f"[INFO] Índice de cámara cambiado a: {self.camera_index}")
            
            # Si el hilo de la cámara está activo, lo reiniciamos para aplicar el cambio
            if self.camera_running:
                print("[INFO] Reiniciando la cámara para aplicar el nuevo índice...")
                self.toggle_camera()  # Detener
                self.after(500, self.toggle_camera)  # Volver a iniciar tras 500ms
        except Exception as e:
            print(f"[ERROR] Error al cambiar índice de cámara: {e}")

    def select_video_file(self):
        """Abre un cuadro de diálogo para seleccionar un archivo de video local."""
        from tkinter import filedialog
        file_path = filedialog.askopenfilename(
            title="Seleccionar archivo de video",
            filetypes=[("Archivos de video", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("Todos los archivos", "*.*")]
        )
        if file_path:
            self.camera_index = file_path
            # Mostrar el nombre del archivo en la interfaz
            file_name = os.path.basename(file_path)
            self.menu_camera.set(f"Video: {file_name}")
            print(f"[INFO] Video local seleccionado: {file_path}")
            
            # Si la cámara está activa, reiniciarla para cargar el video
            if self.camera_running:
                print("[INFO] Reiniciando la cámara para reproducir el video...")
                self.toggle_camera()
                self.after(500, self.toggle_camera)

    def on_mode_change(self):
        """Actualiza el interruptor global de envíos a Telegram."""
        global MODO_AUSENTE
        MODO_AUSENTE = self.switch_mode.get() == 1
        estado = "Modo Ausente (Telegram activo)" if MODO_AUSENTE else "Modo Clínica (Local únicamente)"
        print(f"[INFO] Modo de operación cambiado a: {estado}")

    def update_video_feed(self):
        """Recupera los frames procesados desde la cola y los pinta en la interfaz."""
        if self.camera_running:
            try:
                # Extrae el último frame de la cola (sin bloquear el hilo de interfaz de Tkinter)
                frame = self.frame_queue.get_nowait()
                
                # Conversión de OpenCV (BGR) a formato compatible con Tkinter (RGB y PIL)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                
                # Calcular el tamaño de visualización manteniendo la relación de aspecto original (horizontal o vertical)
                h_img, w_img = frame.shape[:2]
                max_w, max_h = 640, 480
                scale_img = min(max_w / w_img, max_h / h_img)
                display_w = int(w_img * scale_img)
                display_h = int(h_img * scale_img)
                
                # Crear CTkImage y aplicarla al CTkLabel de visualización
                ctk_img = customtkinter.CTkImage(light_image=pil_img, dark_image=pil_img, size=(display_w, display_h))
                self.video_label.configure(image=ctk_img, text="")
                self.video_label.image = ctk_img
            except queue.Empty:
                pass
        else:
            self.video_label.configure(image=None, text="Cámara Apagada - Inicie Cámara para Monitorear")
            
        # Llamarse recursivamente cada 15ms (aprox 60 FPS teóricos en la interfaz)
        self.after(15, self.update_video_feed)

    def update_logs(self):
        """Lee reporte_incidencias.csv y muestra los últimos registros en el cuadro de texto."""
        filename = "reporte_incidencias.csv"
        if os.path.exists(filename):
            try:
                current_size = os.path.getsize(filename)
                if current_size != self.last_csv_size:
                    with open(filename, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    
                    # Cargar todas las líneas del CSV en el textbox
                    log_text = "".join(lines)
                    self.log_textbox.configure(state="normal")
                    self.log_textbox.delete("1.0", "end")
                    self.log_textbox.insert("1.0", log_text)
                    self.log_textbox.configure(state="disabled")
                    self.log_textbox.see("end")  # Autoscroll al final
                    self.last_csv_size = current_size
            except Exception as e:
                print(f"[ERROR] Error al refrescar logs en la GUI: {e}")
                
        # Refrescar logs cada segundo
        self.after(1000, self.update_logs)

    def camera_worker(self):
        """Hilo de trabajo que captura imágenes y computa los modelos localmente."""
        print("[INFO] Hilo secundario: Abriendo cámara física...")
        
        # Abre el dispositivo en el índice seleccionado por el usuario en la GUI
        cam = cv2.VideoCapture(self.camera_index)
        if not cam.isOpened():
            print(f"[ERROR] Hilo secundario: Imposible inicializar cámara en índice {self.camera_index}.")
            self.camera_running = False
            self.btn_camera.configure(text="Iniciar Cámara", fg_color=["#3B8ED0", "#1F6AA5"], hover_color=["#2F71A3", "#144870"])
            return

        time.sleep(0.1)  # Warmup
        
        global prev_gray, active_tracker
        frame_count = 0
        
        while self.camera_running:
            loop_start = time.time()
            ret, frame = cam.read()
            if not ret or frame is None:
                # Si es un archivo de video local, hacemos un bucle infinito (loop) reiniciando la reproducción
                if isinstance(self.camera_index, str) and not self.camera_index.isdigit():
                    cam.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    print("[INFO] Hilo secundario: Bucle de video local reiniciado.")
                    continue
                else:
                    print("[WARN] Hilo secundario: Error al leer cuadro. Reintentando...")
                    time.sleep(0.05)
                    continue
                
            # Redimensionar el frame para procesamiento en tiempo real si es de alta resolución (ej: 1080p o 4K)
            (h_orig, w_orig) = frame.shape[:2]
            if w_orig > 640:
                scale = 640.0 / w_orig
                frame = cv2.resize(frame, (640, int(h_orig * scale)), interpolation=cv2.INTER_AREA)
                
            # No reflejar horizontalmente si es un video local, solo si es una cámara física (int)
            if not isinstance(self.camera_index, str):
                frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            (h, w) = frame.shape[:2]
            
            # Incrementar contador de frames locales del hilo
            frame_count += 1
            
            # --- Procesar Rastro CSRT / Detección Neural ---
            if active_tracker is not None:
                (success, box) = active_tracker.tracker.update(frame)
                if success:
                    (x, y, tracker_w, tracker_h) = [int(v) for v in box]
                    startX, startY = max(0, x), max(0, y)
                    endX, endY = min(w, x + tracker_w), min(h, y + tracker_h)
                    
                    # Re-validación activa con detector neural (cada 30 frames, aprox 1 segundo)
                    if frame_count % 30 == 0:
                        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                                0.007843, (300, 300), 127.5)
                        net.setInput(blob)
                        detections = net.forward()
                        
                        det_found = False
                        best_det_box = None
                        best_conf = 0.0
                        
                        for i in np.arange(0, detections.shape[2]):
                            det_confidence = detections[0, 0, i, 2]
                            if det_confidence > conf:
                                idx = int(detections[0, 0, i, 1])
                                if idx == TARGET_CLASS_ID:
                                    det_box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                                    dStartX, dStartY, dEndX, dEndY = det_box.astype("int")
                                    if det_confidence > best_conf:
                                        best_conf = det_confidence
                                        best_det_box = (dStartX, dStartY, dEndX, dEndY)
                                        det_found = True
                        
                        if det_found:
                            active_tracker.missed_detections = 0
                            iou = calcular_iou((startX, startY, endX, endY), best_det_box)
                            # Si el IoU es muy bajo, el tracker derivó a una esquina/objeto estático y perdió al gato
                            if iou < 0.1:
                                print(f"[INFO] Deriva del tracker detectada (IoU={iou:.2f}). Re-inicializando en nueva detección.")
                                tracker_obj = cv2.TrackerCSRT_create()
                                new_bbox = (best_det_box[0], best_det_box[1], best_det_box[2] - best_det_box[0], best_det_box[3] - best_det_box[1])
                                tracker_obj.init(frame, new_bbox)
                                active_tracker.tracker = tracker_obj
                                active_tracker.bbox = new_bbox
                                startX, startY, endX, endY = best_det_box
                        else:
                            active_tracker.missed_detections += 1
                            # Si el detector no ve al gato durante 3 segundos, liberamos el tracker para evitar falsos positivos
                            if active_tracker.missed_detections >= 3:
                                print(f"[INFO] Detector no ha visto al {active_tracker.label} por 3 segundos. Liberando tracker.")
                                active_tracker.reset()
                                active_tracker = None
                                success = False
                                
                    if success and active_tracker is not None:
                        process_pet(active_tracker, frame, gray, prev_gray, (startX, startY, endX, endY))
                else:
                    print(f"[INFO] Tracker falló para {active_tracker.label}. Reanudando MobileNet.")
                    active_tracker.reset()
                    active_tracker = None
            
            if active_tracker is None:
                # Detección inicial
                blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                        0.007843, (300, 300), 127.5)
                net.setInput(blob)
                detections = net.forward()
                
                for i in np.arange(0, detections.shape[2]):
                    confidence = detections[0, 0, i, 2]
                    if confidence > conf:
                        idx = int(detections[0, 0, i, 1])
                        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                        (startX, startY, endX, endY) = box.astype("int")
                        
                        if idx == 15:  # Persona
                            label = "{}: {:.2f}%".format("Person Detected", confidence * 100)
                            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                            y_pos = startY - 15 if startY - 15 > 15 else startY + 15
                            cv2.putText(frame, label, (startX, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                            
                            global ct, v_thres_H, v_thres_C, v_thres_D
                            print("Motion Detected")
                            ct += 1
                            if ct >= v_thres_H:
                                print("Human Motion Detected")
                                ct = 0
                                v_thres_H = 150
                                v_thres_C = 5
                                v_thres_D = 5
                                
                        elif idx == TARGET_CLASS_ID:
                            # Inicializar tracker CSRT en la ROI de la mascota seleccionada
                            tracker_obj = cv2.TrackerCSRT_create()
                            bbox = (startX, startY, endX - startX, endY - startY)
                            tracker_obj.init(frame, bbox)
                            
                            active_tracker = pet_trackers[idx]
                            active_tracker.tracker = tracker_obj
                            active_tracker.bbox = bbox
                            active_tracker.is_tracking = True
                            print(f"[INFO] Hilo secundario: Tracker CSRT activo para {active_tracker.label}")
                            
                            process_pet(active_tracker, frame, gray, prev_gray, (startX, startY, endX, endY), confidence)
                            break
                            
            # Resetear timers para las mascotas inactivas
            for idx_p, tr_obj in pet_trackers.items():
                if tr_obj != active_tracker:
                    if tr_obj.anomaly_start_time is not None:
                        tr_obj.missed_frames += 1
                        if tr_obj.missed_frames > MAX_MISSED_FRAMES:
                            tr_obj.anomaly_start_time = None
                            tr_obj.anomaly_logged = False
                            tr_obj.missed_frames = 0
                            
            prev_gray = gray.copy()
            
            # Transferencia de frame a la cola para renderizado
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put(frame)
            
            # Evitar picos de CPU y sincronizar la velocidad de reproducción dinámicamente a ~30 FPS
            elapsed = time.time() - loop_start
            time.sleep(max(0.001, 0.033 - elapsed))
            
        cam.release()
        print("[INFO] Hilo secundario de la cámara cerrado correctamente.")

# Lanzamiento de la Aplicación
if __name__ == "__main__":
    app = PetMonitorApp()
    app.mainloop()

