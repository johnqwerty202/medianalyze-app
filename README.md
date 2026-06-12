# MediAnalyze: Interactive Medical Dataset Analysis App

MediAnalyze is a Streamlit web app for classroom demonstration. It supports dataset exploration, PCA, feature selection, model training, prediction simulation, and optional local Llama-assisted explanations through Ollama.

The enhanced version also includes a Demo Guide page, 2D/3D PCA visualization, clinically clearer malignant sensitivity reporting for the built-in breast cancer dataset, model comparison, recommended feature selection for cleaner presentations, and a demo-safe offline explanation mode.

## Setup

```bash
cd medianalyze_app
pip install -r requirements.txt
streamlit run app.py
```

## Optional Local Llama / Ollama Setup

This version does not require Gemini or OpenAI API keys. It can call a local Llama model through Ollama.

1. Install Ollama from https://ollama.com
2. Pull the model:

```bash
ollama pull llama3.2
```

3. Make sure Ollama is running, then start the Streamlit app.

Optional `.env` file:

```env
OLLAMA_MODEL=llama3.2
OLLAMA_URL=http://localhost:11434/api/chat
```

If Ollama is not running, the app automatically shows an offline fallback explanation so the project still works during demonstration.

For a classroom presentation, the AI Explainer defaults to demo-safe offline mode. Uncheck that option inside the app only if Ollama is already running on the presentation computer.

## Disclaimer

This app is for educational demonstration only. It is not a medical diagnosis tool and should not be used for clinical or treatment decisions.
