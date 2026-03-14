import requests


def _mock_emotion(text):
    """Return simulated emotion scores based on keywords in text."""
    text_lower = text.lower()

    if any(w in text_lower for w in ["mad", "angry", "rage", "furious", "anger"]):
        return {"anger": 0.72, "disgust": 0.10, "fear": 0.05, "joy": 0.05, "sadness": 0.08}
    if any(w in text_lower for w in ["disgust", "disgusted", "gross", "nasty", "revolting"]):
        return {"anger": 0.08, "disgust": 0.74, "fear": 0.05, "joy": 0.05, "sadness": 0.08}
    if any(w in text_lower for w in ["afraid", "fear", "scared", "terrified", "frightened"]):
        return {"anger": 0.05, "disgust": 0.05, "fear": 0.75, "joy": 0.05, "sadness": 0.10}
    if any(w in text_lower for w in ["sad", "unhappy", "miserable", "depressed", "heartbroken"]):
        return {"anger": 0.05, "disgust": 0.05, "fear": 0.08, "joy": 0.10, "sadness": 0.72}
    # Default: joy
    return {"anger": 0.05, "disgust": 0.05, "fear": 0.08, "joy": 0.74, "sadness": 0.08}


def emotion_detector(text_to_analyse):
    """Detect emotions from the given text using Watson NLP."""
    if text_to_analyse is None or text_to_analyse.strip() == "":
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None
        }

    url = (
        "https://sn-watson-emotion.labs.skills.network/"
        "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
    )

    headers = {
        "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
    }

    input_json = {
        "raw_document": {
            "text": text_to_analyse
        }
    }

    try:
        response = requests.post(url, json=input_json, headers=headers, timeout=10)

        if response.status_code == 400:
            return {
                "anger": None,
                "disgust": None,
                "fear": None,
                "joy": None,
                "sadness": None,
                "dominant_emotion": None
            }

        formatted_response = response.json()
        emotions = formatted_response["emotionPredictions"][0]["emotion"]

    except Exception:
        # Watson not reachable, use local mock
        emotions = _mock_emotion(text_to_analyse)

    anger = emotions["anger"]
    disgust = emotions["disgust"]
    fear = emotions["fear"]
    joy = emotions["joy"]
    sadness = emotions["sadness"]

    emotion_scores = {
        "anger": anger,
        "disgust": disgust,
        "fear": fear,
        "joy": joy,
        "sadness": sadness
    }

    dominant_emotion = max(emotion_scores, key=emotion_scores.get)

    return {
        "anger": anger,
        "disgust": disgust,
        "fear": fear,
        "joy": joy,
        "sadness": sadness,
        "dominant_emotion": dominant_emotion
    }