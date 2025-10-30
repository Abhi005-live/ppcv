import pandas as pd
from sklearn.linear_model import LogisticRegression
from joblib import dump, load
import os

class PersonalityPredictor:
    def __init__(self, model_path='personality_model.joblib'):
        self.model_path = model_path
        self.model = None

        # If model exists, load it automatically
        if os.path.exists(self.model_path):
            self.model = load(self.model_path)
            print("✅ Loaded existing trained model from disk.")
        else:
            print("⚠️ No saved model found. Please train a new one.")

    def train(self, training_csv_path='training_dataset.csv'):
        """
        Train the logistic regression model using the provided dataset.
        The dataset should have the structure:
        Gender, Age, Openness, Neuroticism, Conscientiousness, Agreeableness, Extraversion, Personality
        """
        # Load dataset
        data = pd.read_csv(training_csv_path)
        data = data.copy()

        # Convert gender to numeric (Male=1, Female=0)
        data.iloc[:, 0] = data.iloc[:, 0].apply(lambda x: 1 if str(x).lower() == "male" else 0)

        # Split features (X) and labels (y)
        X = data.iloc[:, 0:7].values  # First 7 columns are features
        y = data.iloc[:, 7].values    # Last column is personality type

        # Train Logistic Regression model
        self.model = LogisticRegression(
            multi_class='multinomial',
            solver='newton-cg',
            max_iter=1000
        )
        self.model.fit(X, y)

        # Save model to disk
        dump(self.model, self.model_path)
        print(f"✅ Model trained and saved as '{self.model_path}'")

    def predict(self, test_data):
        """
        Predict personality type from given feature list:
        test_data = [gender, age, openness, neuroticism, conscientiousness, agreeableness, extraversion]
        """
        if not self.model:
            raise Exception("⚠️ Model not trained. Call train() first or ensure the saved model exists.")

        try:
            test_data = [float(i) for i in test_data]
            prediction = self.model.predict([test_data])[0]
            return prediction
        except Exception as e:
            print("⚠️ Error in prediction:", e)
            return None


if __name__ == "__main__":
    print("=== Personality Prediction Model ===")
    predictor = PersonalityPredictor()

    # If no model found, train a new one
    if not predictor.model:
        predictor.train('training_dataset.csv')

    print("\nEnter values to test personality prediction:")
    gender = input("Gender (1=Male, 0=Female): ")
    age = input("Age: ")
    openness = input("Openness (1–10): ")
    neuroticism = input("Neuroticism (1–10): ")
    conscientiousness = input("Conscientiousness (1–10): ")
    agreeableness = input("Agreeableness (1–10): ")
    extraversion = input("Extraversion (1–10): ")

    test_input = [gender, age, openness, neuroticism, conscientiousness, agreeableness, extraversion]
    result = predictor.predict(test_input)

    print("\n🎯 Predicted Personality Type:", result)
