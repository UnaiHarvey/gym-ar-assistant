# Gym AR Assistant

A voice assistant for augmented reality glasses, designed for a personal trainer at the gym. The user asks a question out loud, the assistant analyses what the glasses see (a photo or a short video) and answers with an annotated image and a spoken reply.

Built as a pair project for the Human-Computer Interaction course at the University of Alicante. The code, examples and spoken answers are in Spanish.

<table>
  <tr>
    <td align="center" width="33%"><img src="maquinas/ejemplos/salida/press.jpg" alt="Gym machine detected and classified as chest"></td>
    <td align="center" width="33%"><img src="tecnica/ejemplos/salida/sentadilla_no_valida/sentadilla_clave.jpg" alt="Squat with the pose skeleton drawn and the knee marked in red"></td>
    <td align="center" width="33%"><img src="etiquetas/ejemplos/salida/pollo_proteinas.jpg" alt="Nutrition label with the protein value boxed in red"></td>
  </tr>
  <tr>
    <td align="center">"Is this machine for chest?"</td>
    <td align="center">"How's this squat?"</td>
    <td align="center">"How much protein does this have?"</td>
  </tr>
</table>

| Feature | What it does | Main model |
|---|---|---|
| 1. Muscle group of a machine | Says which muscle group the machine in the photo trains | Grounding DINO + CLIP |
| 2. Exercise form check | Says whether one repetition of an exercise is done correctly | MediaPipe Pose Landmarker |
| 3. Nutrition labels | Reads one value from a product's nutrition table | RapidOCR (PaddleOCR) |

## Shared part: voice

All three features share the same voice input and output:

- **Speech to text:** Whisper (`openai/whisper-small`) turns the user's question into text.
- **Text to speech:** Meta's MMS-TTS (`facebook/mms-tts-spa`) turns the answer into audio.

Each feature gets the data it needs (the exercise, the muscle group or the nutrient) from the transcribed question by looking for keywords.

## Feature 1: muscle group of a machine

**Example:** "Is this machine for chest?" with a photo of a machine.

**What it does:** says whether the machine in the photo is for back, chest or legs.

**Models:**
- **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`): an object detector that finds whatever you describe in text. It is asked for "gym machine" and returns where the machine is.
- **CLIP** (`openai/clip-vit-base-patch32`): turns the machine crop into a vector (embedding) that sums up what it looks like.

**How it works:**
1. Grounding DINO finds the machine and crops it.
2. CLIP computes the embedding of the crop.
3. That embedding is compared with those of reference photos for each muscle group. The 5 most similar ones vote (k-NN) and the group with the most votes wins.

**Output:** the photo with the machine boxed and its muscle group, plus the spoken answer.

**Usage:**

```python
from maquinas import clasificar_maquina

grupo, imagen = clasificar_maquina("press.jpeg", "salida/press.jpg")
```

Reference photos in `maquinas/referencias/`, their embeddings in `maquinas/embeddings/` (computed with `calcular_embeddings.py`) and examples in `maquinas/ejemplos/`.

## Feature 2: exercise form check

**Example:** "How's this squat?" with a video of one repetition.

**What it does:** analyses a short video with a single repetition of a squat, push-up or pull-up. It answers whether the repetition is valid, which mistakes it has and how close it is to a well-done reference repetition.

**Model:** MediaPipe Pose Landmarker. It detects 33 body landmarks (shoulders, elbows, hips, knees...) in every frame of the video.

**How it works:**
1. From the body landmarks, the angle of the main joint is computed in every frame: the knee for the squat and the elbow for the push-up and the pull-up.
2. Simple threshold rules detect mistakes. For example, in a squat the knee angle has to reach 90 degrees or less at the lowest point. Serious mistakes make the repetition invalid and minor ones are given as advice.
3. The angle curve is compared with the one from a reference video to give a similarity percentage.

**Output:** the key frame with the skeleton drawn (joints with mistakes in red), the annotated video, a chart comparing both curves and the spoken answer.

**Usage:**

```python
from tecnica import analizar_tecnica

texto, resultado = analizar_tecnica("sentadilla.mp4", "¿qué tal esta sentadilla?", "salida_tecnica")
```

Examples in `tecnica/ejemplos/` and reference videos in `tecnica/referencias/`.

## Feature 3: nutrition labels

**Example:** "How much protein does this have?" with a photo of the nutrition table.

**What it does:** reads the requested value from the label: calories, fat, saturated fat, carbohydrates, sugars, fibre, protein or salt.

**Model:** RapidOCR, a lightweight version of PaddleOCR (text recognition in images). It finds every piece of text in the photo and reads it.

**How it works:**
1. The nutrient is taken from the question with keywords.
2. RapidOCR reads all the text on the label.
3. It looks for the nutrient's label (for example, "Proteínas") and takes the number to its right. For calories it takes the number in front of "kcal".
4. The number is cleaned up, because the OCR sometimes reads the "g" for grams as a "9". If no valid number is left, the assistant asks the user to move the camera closer.

**Output:** the photo with the label and the value boxed in red, and the spoken answer, for example "It has 23 grams of protein per 100 grams".

**Usage:**

```python
from etiquetas import crear_lector, leer_etiqueta

lector = crear_lector()
texto, imagen = leer_etiqueta("pollo.png", "¿Cuántas proteínas tiene?", "salida/pollo.jpg", lector)
```

Examples in `etiquetas/ejemplos/`. On Colab you need `pip install rapidocr_onnxruntime`.
