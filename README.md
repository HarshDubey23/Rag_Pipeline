# Ask questions about the RSNA knee MRI competition blueprint

A Streamlit app and terminal chatbot for one technical PDF. Ask “How does the blueprint evaluate its model?” and compare the answer with the pages the retriever returned. The bundled document describes a competition workflow.

## Run locally

Clone this repository and run these commands from its root in a Python virtual environment.

```sh
python -m pip install -r requirements.txt
```

Create a file named `.env` next to `rag.py`. Set the case-sensitive variable to your Google Gemini API key.

```dotenv
Gemini_API_Key=your-key-here
```

Launch the browser interface with `python -m streamlit run app.py`, or use `python rag.py` for the terminal chat. The first question in the web app builds the index. The CLI builds it on startup. Both require access to the configured Gemini models and reuse the local `chroma_db/` directory on later runs. Use `python rag.py --rebuild` after replacing the PDF to regenerate the embeddings.

## Where the answer comes from

1. PyPDFLoader reads each page. A recursive splitter creates chunks of up to 1,000 characters with 200 characters of overlap.
2. Gemini embeds the chunks. Chroma stores the vectors locally and retrieves the five nearest chunks for a question.
3. The chat model receives the question and the retrieved text, tagged by page. The displayed source list contains the distinct pages of the retrieved chunks. A page in that list can be relevant without supporting every statement in the answer.

Document chunks and questions are sent to Google for embedding and generation. You can inspect the prompt, model identifiers, and page-number conversion in the implementation. [Retrieval and prompting](rag.py) · [Streamlit interface](app.py) · [Source PDF](RSNA_Knee_Abnormality_Winning_Blueprint_TechnicalDoc_v2.0_2026-08-09.pdf)
