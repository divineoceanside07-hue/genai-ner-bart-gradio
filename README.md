## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:
Large amounts of information exist as unstructured text, such as news articles, emails, and reports. To use that text, a system first has to find the key items in it: who is mentioned, which organizations are involved, and where events happen. Doing this by hand is slow and doesn't scale.
### DESIGN STEPS:
Steps
Paste the whole script into one cell and run it. The first line installs packages only if missing, and yours are already installed from the last script.
Wait about a minute on the first run. The test call ner("My name is SriRam...") downloads dslim/bert-base-NER (roughly 400 MB) and loads it. Later runs use the cached copy.
Check the console output. It should print the detected entities (see below).
Open the app. Gradio will print a local URL. In your JupyterHub-style notebook, localhost points at your own computer, so the inline preview may stay blank. Use the proxy URL instead:
https://<your-hub-host>/user/<your-username>/proxy/7860/

If Gradio chose a different port (it picks the next free one if 7860 is taken), use that number in the URL.

Click an example or type your own text, then press Submit.

### PROGRAM:
```python
import sys, os, json, subprocess, importlib
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "gradio", "requests", "python-dotenv", "transformers", "torch"
])

importlib.invalidate_caches()

import requests
import gradio as gr
from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv())

hf_api_key = os.environ.get("HF_API_KEY")

API_URL = os.environ.get(
    "HF_API_NER_BASE",
    "https://api-inference.huggingface.co/models/dslim/bert-base-NER"
)

_local_pipe = None

def get_local_pipe():
    global _local_pipe

    if _local_pipe is None:
        from transformers import pipeline

        _local_pipe = pipeline(
            "token-classification",
            model="dslim/bert-base-NER"
        )

    return _local_pipe

def get_completion(inputs, parameters=None, ENDPOINT_URL=API_URL):

    if hf_api_key:
        headers = {
            "Authorization": f"Bearer {hf_api_key}",
            "Content-Type": "application/json"
        }

        data = {"inputs": inputs}

        if parameters is not None:
            data["parameters"] = parameters

        try:
            response = requests.post(
                ENDPOINT_URL,
                headers=headers,
                data=json.dumps(data),
                timeout=30
            )

            result = response.json()

            if isinstance(result, list):
                return result

            print("API did not return entities, using local model.")
            print("Reply:", result)

        except Exception as e:
            print("API failed, using local model.")
            print("Reason:", e)

    output = get_local_pipe()(inputs)

    for t in output:
        t["score"] = float(t["score"])

    return output

def merge_tokens(tokens):

    merged_tokens = []

    for token in tokens:

        if not all(k in token for k in ("start", "end", "entity", "word")):
            continue

        entity_type = token["entity"].replace("B-", "").replace("I-", "")

        if merged_tokens:

            last = merged_tokens[-1]

            last_entity_type = last["entity"].replace("B-", "").replace("I-", "")

            if entity_type == last_entity_type and token["start"] <= last["end"] + 1:

                word = token["word"]

                if word.startswith("##"):
                    last["word"] += word[2:]
                else:
                    last["word"] += " " + word

                last["end"] = token["end"]

                last["score"] = (
                    last["score"] + token["score"]
                ) / 2

                continue

        merged_tokens.append({
            "start": token["start"],
            "end": token["end"],
            "entity": token["entity"],
            "word": token["word"],
            "score": token["score"]
        })

    return merged_tokens

def ner(input_text):

    output = get_completion(input_text)

    if not output or not isinstance(output, list):
        return {
            "text": input_text,
            "entities": []
        }

    return {
        "text": input_text,
        "entities": merge_tokens(output)
    }

test = ner("My name is Sujal and I live in Chennai")

print("\nDetected Entities:")

for e in test["entities"]:
    print(
        e["word"],
        "->",
        e["entity"],
        round(e["score"], 3)
    )

gr.close_all()

demo = gr.Interface(
    fn=ner,

    inputs=gr.Textbox(
        label="Text to analyze",
        lines=4,
        placeholder="Type or paste a sentence here..."
    ),

    outputs=gr.HighlightedText(
        label="Named Entities"
    ),

    title="Named Entity Recognition (NER)",

    description=(
        "Finds people (PER), organizations (ORG), "
        "locations (LOC) and misc (MISC) in text."
    ),

    examples=[
        "My name is SriRam and I live in Chennai",
        "Google was founded by Larry Page and Sergey Brin in California",
        "Microsoft is headquartered in Redmond, Washington"
    ]
)
demo.launch()
```
### OUTPUT:
<img width="1862" height="897" alt="Screenshot 2026-12-07 140338" src="https://github.com/user-attachments/assets/c8a0cb71-bd4a-493a-b328-f2790bde002c" />

### RESULT:
The NER app correctly highlighted people (SriRam, Larry Page, Sergey Brin), organizations (Google, Microsoft) and locations (Chennai, California, Redmond, Washington) in all three example sentences, with confidence of about 0.9 or higher.
It runs locally with dslim/bert-base-NER through Gradio and merges word pieces into whole names, so it works without an API key.
