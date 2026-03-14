import unittest
from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):

    def test_emotion_anger(self):
        response = emotion_detector("I am really mad about this")
        self.assertEqual(response["dominant_emotion"], "anger")

    def test_emotion_disgust(self):
        response = emotion_detector("I feel disgusted just hearing about this")
        self.assertEqual(response["dominant_emotion"], "disgust")

    def test_emotion_fear(self):
        response = emotion_detector("I am so afraid this will happen")
        self.assertEqual(response["dominant_emotion"], "fear")

    def test_emotion_joy(self):
        response = emotion_detector("I am glad this happened")
        self.assertEqual(response["dominant_emotion"], "joy")

    def test_emotion_sadness(self):
        response = emotion_detector("I am really sad about this")
        self.assertEqual(response["dominant_emotion"], "sadness")


if __name__ == "__main__":
    unittest.main()