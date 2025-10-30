import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer
import pickle
import os


class PersonalityPredictor:
    def __init__(self, model_path='personality_model.pkl'):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.encoder = None
        self.imputer = None

    def load_dataset(self, csv_path):
        """Load dataset from CSV file"""
        print(f"📂 Loading dataset from: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"✅ Dataset loaded successfully with {df.shape[0]} rows and {df.shape[1]} columns.")
        return df

    def preprocess(self, df):
        """Preprocess dataset (handle NaN, encode, scale, split)"""
        print("🔄 Preprocessing data...")

        # Encode gender
        df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

        # Encode target
        self.encoder = LabelEncoder()
        df['Personality (Class label)'] = self.encoder.fit_transform(df['Personality (Class label)'])

        # Select features and target
        X = df[['Gender', 'Age', 'openness', 'neuroticism', 'conscientiousness', 'agreeableness', 'extraversion']]
        y = df['Personality (Class label)']

        # Handle missing values
        self.imputer = SimpleImputer(strategy='mean')
        X_imputed = self.imputer.fit_transform(X)

        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_imputed)

        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        print("✅ Data preprocessing completed.")
        return X_train, X_test, y_train, y_test

    def train(self, csv_path):
        """Train logistic regression model"""
        df = self.load_dataset(csv_path)
        X_train, X_test, y_train, y_test = self.preprocess(df)

        print("🚀 Training model...")
        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✅ Training completed. Accuracy: {accuracy * 100:.2f}%")
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=self.encoder.classes_))

        # Save model
        with open(self.model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'encoder': self.encoder,
                'imputer': self.imputer
            }, f)

        print(f"💾 Model saved as '{self.model_path}'")

    def load_model(self):
        """Load trained model from pickle file"""
        if not os.path.exists(self.model_path):
            print("⚠️ No saved model found. Please train a new one using the dataset.")
            return False

        with open(self.model_path, 'rb') as f:
            saved = pickle.load(f)
            self.model = saved['model']
            self.scaler = saved['scaler']
            self.encoder = saved['encoder']
            self.imputer = saved['imputer']

        print("✅ Model loaded successfully!")
        return True

    def predict(self, gender, age, openness, neuroticism, conscientiousness, agreeableness, extraversion):
        """Predict personality for new data"""
        if not self.model:
            if not self.load_model():
                return None

        input_data = pd.DataFrame([[
            1 if gender.lower() == 'male' else 0,
            age, openness, neuroticism, conscientiousness, agreeableness, extraversion
        ]], columns=['Gender', 'Age', 'openness', 'neuroticism', 'conscientiousness', 'agreeableness', 'extraversion'])

        # Apply imputation + scaling
        input_imputed = self.imputer.transform(input_data)
        scaled_input = self.scaler.transform(input_imputed)

        prediction = self.model.predict(scaled_input)
        personality = self.encoder.inverse_transform(prediction)[0]

        print(f"🧠 Predicted Personality: {personality}")
        return personality


# === Main Run ===
if __name__ == "__main__":
    print("=== Personality Prediction Trainer ===")

    predictor = PersonalityPredictor()
    dataset_file = 'training_dataset.csv'
    predictor.train(dataset_file)
