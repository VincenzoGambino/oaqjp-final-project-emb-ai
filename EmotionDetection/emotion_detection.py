"""Emotion detection using the Watson NLP EmotionPredict service."""
import json
import requests

URL = (
    "https://sn-watson-emotion.labs.skills.network"
    "/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
HEADERS = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")


def emotion_detector(text_to_analyze):
    """Analyse text with Watson NLP and return emotion scores and the dominant emotion."""
    empty_result = {emotion: None for emotion in EMOTIONS}
    empty_result["dominant_emotion"] = None

    payload = {"raw_document": {"text": text_to_analyze}}
    try:
        response = requests.post(URL, json=payload, headers=HEADERS, timeout=10)
    except requests.exceptions.RequestException as error:
        print(error)
        return empty_result

    if response.status_code == 400:
        return empty_result

    emotions = json.loads(response.text)["emotionPredictions"][0]["emotion"]
    result = {emotion: emotions[emotion] for emotion in EMOTIONS}
    result["dominant_emotion"] = max(result, key=result.get)
    return result