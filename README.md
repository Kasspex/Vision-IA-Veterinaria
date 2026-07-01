# Pet Health Monitor: Anomaly Detection via Computer Vision

> Real-time physical anomaly detection (tremors & retching) with local logging and Telegram alerts.

**Pet Health Monitor** is an intelligent, edge-computing surveillance system built using Python, OpenCV, and a custom heuristic classifier. Designed for pets in post-surgical recovery or vulnerable medical states, it leverages real-time video processing to track the animal and analyze dense optical flow to detect physical anomalies like strong tremors or digestive spasms (retching/vomiting). 

To guarantee privacy, all video processing runs locally without relying on cloud computation. It features a modern GUI and offers a **"Clinical Mode"** (for local CSV logging) and an **"Away Mode"** (for instant push notifications via Telegram).

## 🚀 How It Works

* 📷 **Capture & Preprocess**: Captures video frames and applies Frame Skipping and ROI resizing (Edge Computing techniques) to maintain low latency (<100ms).
* 🔍 **Track**: Uses a pre-trained **MobileNet SSD** for initial detection and seamlessly transfers coordinates to a **CSRT Tracker** for stable, continuous monitoring.
* 🧠 **Analyze**: Applies MOG2 Background Subtraction and Farneback Dense Optical Flow to calculate movement vectors, crossing rates, and vertical oscillation.
* 📡 **Notify**: If an anomaly (Tremor or Retching) is detected:
    * Logs the event locally in a `reporte_incidencias.csv` file.
    * Sends an automatic push notification via a Telegram Bot (if Away Mode is active).

## ✨ Key Features

* ⏱️ **Real-time Heuristic Detection**: Mathematically isolates spasmodic patterns without requiring massive clinical datasets.
* 🖥️ **Modern GUI**: Built with `CustomTkinter` featuring dark mode, camera selection, and live log monitoring.
* 🧵 **Multithreaded Architecture**: Separates the OpenCV processing loop from the UI thread to prevent freezing.
* 🔒 **Privacy-First**: No video is uploaded to the cloud; all computer vision tasks run on local hardware.
* 🤖 **Telegram Integration**: Instant alerts delivered directly to your phone.

---

## ⚙️ Setup Instructions

### Clone the repository

*(Note: You will also need the `MobileNet **SSD** deploy.prototxt.txt` and `deploy.caffemodel` files in your project directory).*

### 🤖 Telegram Bot Setup

## Go to **@BotFather** on Telegram.

## Type `/newbot`, choose a name, and follow the prompts. ## Copy the Bot Token provided by BotFather. ## Start a chat with your new bot and send a test message (e.g., *Hello*). ## Get your personal Chat ID by talking to **@userinfobot**. ## Open the main Python script and update the global variables:

```python # --- Telegram Configuration --- TELEGRAM_BOT_TOKEN = *your-telegram-bot-token* TELEGRAM_CHAT_ID = *your-chat-id*

```

---

## 💻 Usage Modes

| Mode | Description |
| --- | --- |
| **Modo Clínica (Local)** | Designed for veterinary environments. Records anomalies exclusively in a local `reporte_incidencias.csv` file for medical review. Alerts are displayed in the GUI console. |
| **Modo Ausente (Telegram)** | Designed for working pet owners. In addition to local logging, it triggers an HTTP POST request to the Telegram API, sending an instant alert to the user's mobile device. |

---

## 📸 Snapshots

- **Cat Tracking (**CSRT**)**
- **Anomaly Detection (Alert)**

*(Note: Replace snapshot URLs with actual screenshots of your CustomTkinter interface and Telegram alerts)*

---

## 🧰 Technologies Used

| Area | Technology |
| --- | --- |
| **Programming Language** | Python 3 |
| **Computer Vision** | OpenCV, Dense Optical Flow (Farneback) |
| **Object Tracking** | MobileNet SSD (Caffe), CSRT Tracker |
| **GUI Framework** | CustomTkinter, Pillow |
| **Bot Integration** | Telegram API (via requests) |
| **Concurrency** | threading, queue |

```

```
