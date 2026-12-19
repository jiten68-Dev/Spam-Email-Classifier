# 📧 Spam Email Classifier with Dynamic Dataset Engine

An end-to-end Machine Learning based Spam Email Classifier developed as a college minor project. The system combines a custom Multinomial Naive Bayes classifier (achieving **98.39% accuracy**) with a **Dynamic Dataset Engine** and **Real-Time Gmail OAuth 2.0 Inbox Scanner**.

---

## 👥 Project Team Members
- **Jitendra Kumar Naik**
- **L Ruchita**
- **Prabash Ranjan Gahir**

---

## 🚀 Key Features

### 1. 📊 Dynamic Dataset Engine (`dynamic_dataset.py`)
- **Dynamic Data Generation**: Synthesizes realistic, randomized spam (phishing, lottery, crypto, bank alerts) and legitimate ham (college notices, meeting reminders, transaction OTPs) streams on demand.
- **Dynamic Heterogeneous Ingestion**: Automatically detects message and label columns from arbitrary external **CSV**, **JSON**, or raw **TXT** stream inputs without hardcoded schemas.
- **Live Output Generation**: Computes real-time predictions (`spam` vs `ham`), normalized probabilities, confidence percentages, and explainable feature attribution (top trigger keywords).
- **Exporting Capabilities**: Exports classified dynamic batches directly to downloadable **CSV** and **JSON** files.

### 2. 🧠 Naive Bayes Machine Learning Model (`model.py`)
- Implemented from scratch using Bayes' theorem with Laplace smoothing.
- High accuracy of **98.39%** on 5,572 training/testing messages.
- Normalized probability estimation via log-sum-exp stabilization.
- Feature importance attribution (log-likelihood ratio) for explainable AI.

### 3. 🔐 Automated Gmail Scanner via Google OAuth 2.0 (`gmail_client.py`)
- Read-only (`gmail.readonly`) integration with the official Google Gmail API.
- Direct inbox scanning and batch classification into Spam and Legitimate categories.
- Mock fallback mode available for instant testing without OAuth configuration.

### 4. 🌐 Modern Web Interface (`frontend/`)
- Responsive dark-mode glassmorphic dashboard with live KPI counters.
- Interactive Dynamic Dataset Explorer (`/dynamic-dataset`) with parameter sliders, dropzone file upload, and custom message tester.
- Searchable, filterable dynamic results table with trigger chips and detailed modal inspector.

---

## 📂 Project Structure

```
minor_project/
│
├── app.py                     # Flask web server and REST API endpoints
├── dynamic_dataset.py         # Dynamic dataset generator, reader, and live output pipeline
├── model.py                   # Multinomial Naive Bayes model with probability & explainability
├── preprocess.py              # Text cleaning, regex normalization, and tokenization
├── train.py                   # Model training script
├── evaluate.py                # Model evaluation (accuracy, confusion metrics)
├── gmail_client.py            # Google OAuth 2.0 and Gmail API client
├── requirements.txt           # Python dependencies
│
├── data/
│   ├── dataset.csv            # Static training dataset (~5,572 labeled records)
│   ├── SMSSpamCollection      # Raw source dataset
│   └── dynamic_output.csv     # Auto-exported dynamic classification results
│
├── model/
│   └── trained_model.pkl      # Serialized trained Naive Bayes model
│
└── frontend/
    ├── index.html             # Landing page
    ├── dynamic_dataset.html   # Dynamic dataset explorer & live output interface
    ├── gmail_dashboard.html   # Real-time Gmail inbox scanner dashboard
    ├── login.html             # Google OAuth login interface
    └── style.css              # Custom styling
```

---

## ⚡ Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```

### 3. Evaluate Model Performance
```bash
python evaluate.py
```

### 4. Run the Dynamic Dataset Engine via CLI
Generate 10 dynamic messages, read them, display the output table, and export to CSV:
```bash
python dynamic_dataset.py --samples 10 --export data/dynamic_output.csv
```

Read an external custom CSV file dynamically:
```bash
python dynamic_dataset.py --file data/dataset.csv
```

Classify a direct dynamic message:
```bash
python dynamic_dataset.py --text "Urgent: Your account has been compromised. Click here to verify."
```

### 5. Launch the Web Application
```bash
python app.py
```
Open your browser and navigate to:
- **Home**: `http://localhost:5000/`
- **Dynamic Dataset Engine**: `http://localhost:5000/dynamic-dataset`
- **Gmail Scanner**: `http://localhost:5000/gmail-dashboard`

---

## 📄 License
Academic Minor Project &copy; 2026. Developed for educational and demonstration purposes.
