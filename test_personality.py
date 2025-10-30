import pickle
import pandas as pd
import os

class PersonalityPredictor:
    def __init__(self, model_path='personality_model.pkl'):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.encoder = None
        self.imputer = None
        self.load_model()

    def load_model(self):
        """Load the trained model"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError("⚠️ Model file not found. Please train the model first using train_personality.py")

        with open(self.model_path, 'rb') as f:
            saved = pickle.load(f)
            self.model = saved['model']
            self.scaler = saved['scaler']
            self.encoder = saved['encoder']
            self.imputer = saved['imputer']

        print("✅ Model loaded successfully!")

    def predict(self, gender, age, openness, neuroticism, conscientiousness, agreeableness, extraversion):
        """Predict personality from given inputs"""
        # Convert gender
        gender_val = 1 if str(gender).lower() == 'male' else 0

        # Prepare DataFrame
        data = pd.DataFrame([[gender_val, age, openness, neuroticism,
                              conscientiousness, agreeableness, extraversion]],
                            columns=['Gender', 'Age', 'openness', 'neuroticism',
                                     'conscientiousness', 'agreeableness', 'extraversion'])

        # Impute missing & scale
        data_imputed = self.imputer.transform(data)
        data_scaled = self.scaler.transform(data_imputed)

        # Predict
        pred = self.model.predict(data_scaled)
        result = self.encoder.inverse_transform(pred)[0]
        return result


if __name__ == "__main__":
    print("=== Personality Prediction Tester ===")
    predictor = PersonalityPredictor()

    # Get user input
    gender = input("Gender (Male/Female): ")
    age = float(input("Age: "))
    openness = float(input("Openness (1–10): "))
    neuroticism = float(input("Neuroticism (1–10): "))
    conscientiousness = float(input("Conscientiousness (1–10): "))
    agreeableness = float(input("Agreeableness (1–10): "))
    extraversion = float(input("Extraversion (1–10): "))

    # Predict
    result = predictor.predict(gender, age, openness, neuroticism, conscientiousness, agreeableness, extraversion)

    print(f"\n🎯 Predicted Personality Type: {result}")
