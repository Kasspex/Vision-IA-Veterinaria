# Plan de Implementación - GUI Moderno y Alertas de Telegram para Monitoreo de Mascotas

Este plan detalla los pasos para encapsular el motor de monitoreo de mascotas existente en una interfaz gráfica moderna utilizando la biblioteca `customtkinter` e integrar notificaciones automáticas por Telegram.

## User Review Required

> [!IMPORTANT]
> **Instalación de Dependencias**: Para implementar la interfaz moderna y las notificaciones por Telegram, debemos instalar las siguientes dependencias en el entorno virtual (`.venv`):
> - `customtkinter` (para la interfaz moderna)
> - `pillow` (para convertir imágenes de OpenCV a un formato compatible con Tkinter/customtkinter)
> - `requests` (para enviar las peticiones HTTP a la API de Telegram)
>
> Se ejecutará el siguiente comando:
> ```bash
> .venv/Scripts/pip install customtkinter pillow requests
> ```
> Por favor apruebe esta instalación.

> [!WARNING]
> **Modelo de Concurrencia de Video**: Para evitar que la interfaz de CustomTkinter se congele al capturar video con OpenCV, utilizaremos un hilo secundario (`threading.Thread`) para la captura y el procesamiento de flujo óptico. La imagen procesada se enviará al hilo principal mediante una cola segura (`queue.Queue`) y se actualizará el widget visual (`CTkLabel`) mediante el planificador `.after()` del hilo principal de Tkinter.

## Proposed Changes

### Componente: Motion Detection GUI Script

Refactorizaremos el script principal para crear una aplicación basada en clases (`PetMonitorApp` heredando de `customtkinter.CTk`) y añadiremos la lógica de soporte en [Motion Detection.py](file:///c:/Users/felip/OneDrive/Documentos/Archivos%20Universidad/SEMESTRE%208/APRENDIZAJE%20AUTOMATICO/Proyecto/Motion%20Detection.py).

#### [MODIFY] [Motion Detection.py](file:///c:/Users/felip/OneDrive/Documentos/Archivos%20Universidad/SEMESTRE%208/APRENDIZAJE%20AUTOMATICO/Proyecto/Motion%20Detection.py)

1. **Estructura del Proyecto**:
   - Mantener las clases `FallbackPetClassifier` y `PetTracker`, así como la función unificada `process_pet()` sin modificar su lógica matemática y heurísticas.
   - Enlazar la llamada de anomalías con el envío de alertas de Telegram.

2. **Integración de Alertas de Telegram**:
   - Crear una función `enviar_alerta_telegram(mensaje)` que realice una petición POST de forma asíncrona o directa hacia la API de Telegram:
     `https://api.telegram.org/bot<BOT_TOKEN>/sendMessage`
   - Definir variables `BOT_TOKEN = ""` y `CHAT_ID = ""` para que el usuario las complete.
   - Validar que las notificaciones solo se envíen si el "Modo Ausente" está activo en la interfaz gráfica.

3. **Arquitectura de Interfaz con `customtkinter`**:
   - Definir una ventana principal con layout grid de 2 columnas:
     - **Columna Izquierda (Control)**:
       - Botón CTkButton para Iniciar/Detener la cámara.
       - Menú CTkOptionMenu para perfiles:
         - `"Tomás (Gato)"` -> tracker ID 8
         - `"Pacho (Gato)"` -> tracker ID 8
         - `"Pincher (Perro)"` -> tracker ID 12
       - Interruptor CTkSwitch para alternar entre "Modo Clínica" (registro local CSV) y "Modo Ausente" (registro local + Telegram).
     - **Columna Derecha (Visualización)**:
       - `CTkLabel` que servirá de contenedor para mostrar los frames procesados en tiempo real.
       - `CTkTextbox` para ver la consola en vivo con las últimas líneas de `reporte_incidencias.csv`.

4. **Gestión del Hilo de Captura y Procesamiento**:
   - Crear un hilo de trabajo (`Worker Thread`) que ejecute el bucle de OpenCV, extraiga frames, detecte, rastree e invoque a `process_pet`.
   - Utilizar una cola (`queue.Queue`) de tamaño máximo 1 para pasar los frames procesados al hilo principal.
   - Crear una tarea periódica en la interfaz usando `.after()` para leer de la cola de frames, convertir las imágenes BGR de OpenCV a formato PIL / `CTkImage`, y actualizar el widget visual de forma segura.
   - Monitorear periódicamente el archivo `reporte_incidencias.csv` para cargar nuevas incidencias en el cuadro de texto.

## Verification Plan

### Automated Tests
- Ejecutaremos un script de validación para garantizar que `customtkinter`, `pillow` y `requests` se importen y que las clases de la aplicación compilen sin problemas.

### Manual Verification
- Iniciar la aplicación y verificar visualmente que se despliega la interfaz oscura con el panel de 2 columnas, que la cámara inicia y se visualiza sin congelar los controles y que las alertas se registran localmente.
