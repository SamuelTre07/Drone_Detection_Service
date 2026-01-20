# Drone Detection Service (YOLOv11)

## 1. Problem Description

The increasing availability of low-cost drones has introduced safety, security, and monitoring challenges in both civilian and industrial environments. Detecting drones reliably from images is a non-trivial computer vision problem due to scale variation, background clutter, and class imbalance.

This project builds an **end-to-end machine learning service** for **drone detection in images**. Given an input image, the system detects the presence of drones and returns bounding boxes around detected objects.

The solution is designed as a **production-style ML system**, consisting of:

* A **model inference backend** exposed via a REST API
* A **visual frontend** that allows users to upload images and inspect predictions
* Full **containerization** using Docker and Docker Compose

The service is intended to be used as an automated visual inspection or monitoring component where drone presence needs to be identified quickly and consistently.

---

## Application Demo

Below is a screenshot of the Streamlit frontend interacting with the FastAPI backend:

![Drone Detection Demo](assets/app_demo.png)

---

## 2. Project Structure

```text
Drone_Detection_Service/
│
├── Drone_Detection_Using_YOLOv11.ipynb   # EDA, model training, experimentation
├── compose.yaml                         # Docker Compose configuration
├── README.md
│
├── backend/
│   ├── Dockerfile
│   ├── app.py                           # FastAPI application
│   ├── predict.py                      # ONNX inference logic
│   ├── preprocessing.py                # Image preprocessing pipeline
│   ├── post_inference.py               # NMS and box resizing
│   ├── config.py                       # Thresholds and config
│   ├── drone_yolo11_v1.onnx             # Exported trained model
│   ├── pyproject.toml / uv.lock         # Dependency management
│
├── frontend/
│   ├── Dockerfile
│   ├── frontend.py                     # Streamlit application
│   ├── visualize.py                    # Bounding box rendering
│   ├── pyproject.toml / uv.lock
│
├── models/
│   └── drone_yolo11_v1.onnx             # Stored model artifact
│
└── test/
    └── images for testing
```

---

## 3. Data and Exploratory Analysis

The dataset consists of images containing drones and non-drone scenes, used to train an object detection model. The dataset used was compiled and curated by me, and it can be accessed at my [Drone Detection Dataset](https://github.com/SamuelTre07/Drone_Detection_Dataset) repo linked.

---

## 4. Model Training

Model development was carried out in the notebook:

* Architecture: **YOLOv11**
* Task: **Single-class object detection**
* Multiple training iterations were explored, varying learning rates and data augmentation strategies.

The final model was exported to **ONNX** format for efficient and framework-independent inference.

---

## 5. Exporting Training Logic

The training and experimentation process is documented in the notebook.
The **inference logic** was fully exported into standalone Python modules used by the backend service:

* `preprocessing.py`
* `predict.py`
* `post_inference.py`

This ensures a clean separation between experimentation and deployment.

---

## 6. Reproducibility

* All dependencies are pinned using **`uv`** (`pyproject.toml` and `uv.lock`)
* The trained model artifact is committed
* The entire system can be reproduced via Docker without local environment setup

### Rerunning the notebook
The notebook used in experimentation was run in Google Colaboratory, which provided free GPU compute that helped immensely in training and experimentation. These are the steps to follow to run the notebook in Google Colab:

- Download the Dataset by cloning the repo [here](https://github.com/SamuelTre07/Drone_Detection_Dataset).
- Then, in your Google Drive account, create a folder `ML_Directory`. Inside this directory, create another directory named `Drone_Detection_YOLO`. It is the project folder, and inside it is where all the model artifacts will live.
- Inside `Drone_Detection_YOLO` directory, create a folder `dataset`. The dataset should be inside this folder.
- Then upload the `train/` and `val/` folders to the `dataset` folder created in your Google Drive account.
- Now, you can run the notebook in the Colaboratory linked with the Google Account used above, and the notebook will run seamlessly.

---

## 7. Model Deployment

### Backend (FastAPI)

The backend exposes a REST API for inference.

**Endpoint:**

* `POST /detect/fromfile`

**Request:**

* Multipart form upload with an image file

**Response:**

```json
{
  "pred_boxes": [
    [cx, cy, w, h, confidence],
    ...
  ]
}
```

Edge cases such as images with no detected drones are handled gracefully by returning an empty list.

---

## 8. Dependency and Environment Management

This project uses **`uv`** for fast and reproducible dependency management.

Each service (backend and frontend) has:

* Its own isolated environment
* Independent dependency resolution
* Separate Docker image

---

## 9. Containerization and Running the Project

### a. Running with Docker Compose (Recommended)

First, clone the project using:

```bash
git clone https://github.com/SamuelTre07/Drone_Detection_Service.git
   cd Drone_Detection_Service
```

Build the images:

```bash
docker build -t backend-drone-detection:001 backend/
docker build -t frontend-drone-detection:002 frontend/
```

Start the system:

```bash
docker compose up -d
```

#### Accessing the Application

* **Frontend (Streamlit):**
  [http://localhost:8501](http://localhost:8501)

* **Backend (FastAPI):**
  [http://localhost:9012](http://localhost:9012)
  Swagger UI available at `/docs`

The frontend automatically communicates with the backend via the Docker network using service names.

---

### b. Running Locally

To run this locally, first ensure that you are using `Python 3.12` or above. First install uv:

```bash
pip install uv
```

Then you create virtual environments in both `frontend/` and `backend/` subdirectories. After that, you run `app.py` in `backend/` and `frontend.py` in `frontend/`. These should be run in different terminal interfaces. Navigating to `backend/` first;

```bash
cd backend
uv sync
uv run app.py
```

Then to `frontend/`:

```bash
cd frontend
uv sync
uv run streamlit run frontend.py
```

> Streamlit applications must be started using `streamlit run`!

#### Accessing the application

* **Frontend (Streamlit):**
  [http://localhost:8501](http://localhost:8501)

* **Backend (FastAPI):**
  [http://localhost:9012](http://localhost:9012)
  Swagger UI available at `/docs`

## 10. Cloud Deployment

Cloud deployment is not included in this submission.
However, the application is fully containerized and can be deployed to any Docker-compatible platform (e.g. AWS ECS, GCP Cloud Run, Azure Container Apps).

---

## 11. Notes

* This project is submitted as **Capstone Project 2** for **ML Zoomcamp**
