# Quick Start Guide

Get the RAG demo running in 5 minutes!

## Prerequisites

- Python 3.12 via `pyenv` (virtualenv: `ragdemo`)
- Node.js 18+
- Ollama (download from https://ollama.ai)

## Start Ollama (Terminal 1)

```bash
# If you haven't downloaded Ollama yet, visit https://ollama.ai
ollama serve

# In another terminal, download a model (one time only)
ollama pull deepseek-r1
```

Keep this terminal running.

## Start Backend (Terminal 2)

```bash
pyenv activate ragdemo
cd backend

# Install dependencies (first time only)
pip install -r requirements.txt

# Start the server
python app.py
```

You should see: `✓ Ollama connected successfully`

## Start Frontend (Terminal 3)

```bash
cd frontend

npm install   # first time only
npm run dev
```

The app opens at http://localhost:3000

## Try It Out

1. **Upload a sample document**:
   - Drag `../samples/machine-learning.txt` onto the upload area
   
2. **Ask a question**:
   - Type: "What is supervised learning?"
   - Click Ask
   
3. **See results**:
   - Reads from your document
   - Generates an answer using your local LLM
   - Shows relevant excerpts with confidence scores

## Next Steps

- Upload your own `.txt` documents
- Try different questions
- Read `.github/copilot-instructions.md` for technical architecture details
- Change `OLLAMA_MODEL` in `backend/.env` to try different LLMs

## Troubleshooting

**"Ollama not responding"**
- Make sure `ollama serve` is running in Terminal 1

**"Port already in use"**
- Backend uses port 8000, Frontend uses port 3000
- Stop other processes using those ports

**Slow responses**
- Using `deepseek-r1`? Try `ollama pull orca-mini` for faster inference
- First query is slower while model loads

## Tips

- Smaller files = faster processing
- Keep questions specific to your documents
- Models run locally = no API costs, more privacy
