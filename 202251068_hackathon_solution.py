"""
Prowess Hackathon - Loan Delinquency Classification Model
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
import os


class LoanClassificationModel:
    """Classification model for loan delinquency prediction"""
    
    def __init__(self, data_path):
        """Initialize model with data path"""
        self.data_path = data_path
        self.df = None
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        self.target_column = 'acc_now_delinq'
        self.imputer = SimpleImputer(strategy='median')
        self.categorical_cols = []
        
    def load_data(self):
        """Load training data"""
        self.df = pd.read_csv(self.data_path, encoding='latin-1')
        return self
    
    def preprocess_data(self):
        """Preprocess and clean data"""
        
        # Remove ID column
        if 'ID' in self.df.columns:
            self.df = self.df.drop('ID', axis=1)
        
        # Separate target and features
        y = self.df[self.target_column].copy()
        X = self.df.drop(self.target_column, axis=1).copy()
        
        # Convert target to binary
        y_binary = (y > 0).astype(int)
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        for col in categorical_cols:
            X[col] = X[col].fillna('Unknown')
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
        
        # Handle numerical variables
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X[numerical_cols] = self.imputer.fit_transform(X[numerical_cols])
        
        X = X.dropna(axis=1, how='all')
        
        self.feature_columns = X.columns.tolist()
        self.X = X
        self.y = y_binary
        
        return self
    
    def train_model(self, test_size=0.2):
        """Train and evaluate model"""
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, stratify=self.y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        self.scores = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'auc_roc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return self
    
    def predict_validation(self, validation_data_path):
        """Make predictions on validation dataset"""
        
        if not os.path.exists(validation_data_path):
            return self
        
        try:
            val_df = pd.read_csv(validation_data_path, encoding='latin-1')
            val_ids = val_df['ID'].copy()
            
            # Remove ID and target
            if 'ID' in val_df.columns:
                val_df = val_df.drop('ID', axis=1)
            if self.target_column in val_df.columns:
                val_df = val_df.drop(self.target_column, axis=1)
            
            # Apply same preprocessing with error handling for unseen categories
            for col in self.label_encoders.keys():
                if col in val_df.columns:
                    val_df[col] = val_df[col].fillna('Unknown')
                    try:
                        val_df[col] = self.label_encoders[col].transform(val_df[col])
                    except ValueError:
                        # Handle unseen categories by mapping to 0 (or a default class)
                        def encode_with_default(x):
                            try:
                                return self.label_encoders[col].transform([x])[0]
                            except ValueError:
                                return self.label_encoders[col].transform(['Unknown'])[0]
                        val_df[col] = val_df[col].apply(encode_with_default)
            
            # Get numerical columns for imputation
            numerical_cols = val_df.select_dtypes(include=[np.number]).columns.tolist()
            
            # Apply imputation using stored imputer
            if numerical_cols:
                val_df[numerical_cols] = self.imputer.transform(val_df[numerical_cols])
            
            # Ensure same columns
            for col in self.feature_columns:
                if col not in val_df.columns:
                    val_df[col] = 0
            
            val_df = val_df[self.feature_columns]
            
            # Predict
            val_scaled = self.scaler.transform(val_df)
            predictions = self.model.predict(val_scaled)
            probabilities = self.model.predict_proba(val_scaled)[:, 1]
            
            self.validation_results = pd.DataFrame({
                'ID': val_ids.values,
                'Predicted_Delinquent': predictions,
                'Probability': probabilities
            })
            
        except Exception as e:
            print(f"Error in validation: {str(e)}")
        
        return self
    
    def save_results(self, output_dir='.'):
        """Save results to files"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save predictions
        if hasattr(self, 'validation_results'):
            output_file = os.path.join(output_dir, 'validation_predictions.csv')
            self.validation_results.to_csv(output_file, index=False)
        
        # Save scores
        scores_file = os.path.join(output_dir, 'model_scores.txt')
        with open(scores_file, 'w') as f:
            f.write("PROWESS HACKATHON - MODEL SCORES\n")
            f.write("=" * 50 + "\n\n")
            f.write("TEST SET PERFORMANCE:\n")
            for metric, value in self.scores.items():
                f.write(f"{metric.upper():15} : {value:.4f}\n")
        
        # Save feature importance
        importance_file = os.path.join(output_dir, 'feature_importance.csv')
        feature_importance = pd.DataFrame({
            'Feature': self.feature_columns,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        feature_importance.to_csv(importance_file, index=False)
        
        return self
    
    def run_pipeline(self, validation_path=None):
        """Execute complete pipeline"""
        
        self.load_data()
        self.preprocess_data()
        self.train_model()
        
        if validation_path:
            self.predict_validation(validation_path)
        
        self.save_results('/Users/rohitlokhande/Desktop/prowess/output')
        
        return self


# Main execution
if __name__ == "__main__":
    model = LoanClassificationModel(
        data_path='/Users/rohitlokhande/Desktop/prowess/Main_Data.csv'
    )
    
    model.run_pipeline()
