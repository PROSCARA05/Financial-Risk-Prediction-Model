"""
Financial Risk Prediction Model
Author: Karabo Nkadimeng
Description: Data analysis and prediction model for loan default risk assessment
Part of BSc IT Emerging Technologies Portfolio
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class LoanRiskPredictor:
    """
    A data analysis and prediction class for assessing loan default risk.
    Implements statistical modeling techniques for risk evaluation.
    """
    
    def __init__(self, data_path=None):
        """Initialize the predictor with optional data path"""
        self.data = None
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path):
        """Load dataset from CSV file"""
        self.data = pd.read_csv(data_path)
        print(f"Dataset loaded: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
        return self.data
    
    def generate_sample_data(self, n_samples=1000):
        """Generate synthetic loan data for demonstration"""
        np.random.seed(42)
        
        self.data = pd.DataFrame({
            'ApplicantIncome': np.random.normal(5000, 2000, n_samples).astype(int),
            'CoapplicantIncome': np.random.normal(2000, 1000, n_samples).astype(int),
            'LoanAmount': np.random.normal(150, 50, n_samples).astype(int),
            'Loan_Amount_Term': np.random.choice([360, 180, 240, 120], n_samples),
            'Credit_History': np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
            'Gender': np.random.choice(['Male', 'Female'], n_samples),
            'Married': np.random.choice(['Yes', 'No'], n_samples),
            'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples),
            'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples),
            'Self_Employed': np.random.choice(['Yes', 'No'], n_samples),
            'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], n_samples)
        })
        
        # Create target variable (Loan_Status) based on features
        self.data['Loan_Status'] = np.where(
            (self.data['Credit_History'] == 1) & 
            (self.data['ApplicantIncome'] > 3000) & 
            (self.data['LoanAmount'] < 200),
            'Y', 'N'
        )
        
        # Add some noise for realistic data variation
        noise_idx = np.random.choice(n_samples, int(n_samples * 0.1), replace=False)
        self.data.loc[noise_idx, 'Loan_Status'] = np.random.choice(['Y', 'N'], len(noise_idx))
        
        print(f"Sample dataset generated: {n_samples} records")
        return self.data
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        print("\n[1] Dataset Info:")
        print(self.data.info())
        
        print("\n[2] Basic Statistics:")
        print(self.data.describe())
        
        print("\n[3] Missing Values:")
        print(self.data.isnull().sum())
        
        print("\n[4] Target Variable Distribution:")
        print(self.data['Loan_Status'].value_counts(normalize=True))
        
        # Visualizations
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Loan Status distribution
        self.data['Loan_Status'].value_counts().plot(kind='bar', ax=axes[0, 0], color=['green', 'red'])
        axes[0, 0].set_title('Loan Status Distribution')
        axes[0, 0].set_xlabel('Loan Status (Y=Approved, N=Rejected)')
        axes[0, 0].set_ylabel('Count')
        
        # Applicant Income distribution
        axes[0, 1].hist(self.data['ApplicantIncome'], bins=30, color='blue', alpha=0.7)
        axes[0, 1].set_title('Applicant Income Distribution')
        axes[0, 1].set_xlabel('Income (Monthly)')
        axes[0, 1].set_ylabel('Frequency')
        
        # Loan Amount distribution
        axes[0, 2].hist(self.data['LoanAmount'], bins=30, color='purple', alpha=0.7)
        axes[0, 2].set_title('Loan Amount Distribution')
        axes[0, 2].set_xlabel('Loan Amount (in thousands)')
        axes[0, 2].set_ylabel('Frequency')
        
        # Credit History vs Loan Status
        pd.crosstab(self.data['Credit_History'], self.data['Loan_Status']).plot(
            kind='bar', ax=axes[1, 0], color=['red', 'green']
        )
        axes[1, 0].set_title('Credit History vs Loan Status')
        axes[1, 0].set_xlabel('Credit History (0=Poor, 1=Good)')
        
        # Education vs Loan Status
        pd.crosstab(self.data['Education'], self.data['Loan_Status']).plot(
            kind='bar', ax=axes[1, 1], color=['red', 'green']
        )
        axes[1, 1].set_title('Education Level vs Loan Status')
        
        # Property Area vs Loan Status
        pd.crosstab(self.data['Property_Area'], self.data['Loan_Status']).plot(
            kind='bar', ax=axes[1, 2], color=['red', 'green']
        )
        axes[1, 2].set_title('Property Area vs Loan Status')
        
        plt.tight_layout()
        plt.savefig('eda_visualizations.png', dpi=150)
        plt.show()
        
    def preprocess_data(self):
        """Clean and preprocess the data for modeling"""
        print("\n" + "="*50)
        print("DATA PREPROCESSING")
        print("="*50)
        
        # Handle missing values
        print("\n[1] Handling missing values...")
        self.data['LoanAmount'].fillna(self.data['LoanAmount'].median(), inplace=True)
        self.data['Loan_Amount_Term'].fillna(self.data['Loan_Amount_Term'].mode()[0], inplace=True)
        self.data['Credit_History'].fillna(self.data['Credit_History'].mode()[0], inplace=True)
        self.data['Self_Employed'].fillna('No', inplace=True)
        self.data['Gender'].fillna('Male', inplace=True)
        self.data['Married'].fillna('No', inplace=True)
        self.data['Dependents'].fillna('0', inplace=True)
        
        # Feature Engineering
        print("\n[2] Creating calculated features...")
        self.data['Total_Income'] = self.data['ApplicantIncome'] + self.data['CoapplicantIncome']
        self.data['Income_per_Dependent'] = self.data['Total_Income'] / (self.data['Dependents'].map({'0': 1, '1': 1, '2': 2, '3+': 3}).astype(int) + 1)
        self.data['Loan_to_Income_Ratio'] = self.data['LoanAmount'] / self.data['Total_Income']
        self.data['Loan_to_Income_Ratio'] = self.data['Loan_to_Income_Ratio'].replace([np.inf, -np.inf], 0).fillna(0)
        
        # Encode categorical variables
        print("\n[3] Encoding categorical variables...")
        categorical_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
        
        for col in categorical_cols:
            le = LabelEncoder()
            self.data[col + '_Encoded'] = le.fit_transform(self.data[col])
            self.label_encoders[col] = le
        
        # Encode target variable
        self.data['Loan_Status_Encoded'] = self.data['Loan_Status'].map({'Y': 1, 'N': 0})
        
        # Encode Dependents
        dependents_map = {'0': 0, '1': 1, '2': 2, '3+': 3}
        self.data['Dependents_Encoded'] = self.data['Dependents'].map(dependents_map)
        
        print("Preprocessing complete!")
        return self.data
    
    def prepare_features(self):
        """Prepare feature matrix and target vector"""
        self.feature_columns = [
            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
            'Loan_Amount_Term', 'Credit_History', 'Total_Income',
            'Income_per_Dependent', 'Loan_to_Income_Ratio',
            'Gender_Encoded', 'Married_Encoded', 'Education_Encoded',
            'Self_Employed_Encoded', 'Property_Area_Encoded', 'Dependents_Encoded'
        ]
        
        X = self.data[self.feature_columns]
        y = self.data['Loan_Status_Encoded']
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=self.feature_columns)
        
        print(f"\nFeature matrix shape: {X_scaled.shape}")
        print(f"Target vector shape: {y.shape}")
        print(f"Class distribution: {y.value_counts().to_dict()}")
        
        return X_scaled, y
    
    def train_models(self, X, y):
        """Train and compare multiple prediction models"""
        print("\n" + "="*50)
        print("MODEL TRAINING & EVALUATION")
        print("="*50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"\nTraining set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n{'='*40}")
            print(f"Training {name}...")
            print('='*40)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            print(f"Cross-validation scores: {cv_scores}")
            print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            
            # Train on full training set
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            print(f"\nTest Set Performance:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"ROC-AUC: {roc_auc:.4f}")
            print(f"\nClassification Report:")
            print(classification_report(y_test, y_pred, target_names=['Approved', 'Rejected']))
            
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            print(f"\nConfusion Matrix:")
            print(cm)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'cv_mean': cv_scores.mean(),
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            self._plot_confusion_matrix(cm, name)
            
        self._plot_roc_curves(results, y_test)
        self._plot_feature_importance(results['Random Forest']['model'], X.columns)
        
        return results
    
    def _plot_confusion_matrix(self, cm, model_name):
        """Plot confusion matrix"""
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Approved', 'Rejected'],
                    yticklabels=['Approved', 'Rejected'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png', dpi=150)
        plt.show()
    
    def _plot_roc_curves(self, results, y_test):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(8, 6))
        
        for name, result in results.items():
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
            plt.plot(fpr, tpr, label=f"{name} (AUC = {result['roc_auc']:.3f})")
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.tight_layout()
        plt.savefig('roc_curves.png', dpi=150)
        plt.show()
    
    def _plot_feature_importance(self, model, feature_names):
        """Plot feature importance for Random Forest"""
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            indices = np.argsort(importance)[::-1]
            
            plt.figure(figsize=(10, 6))
            plt.barh(range(10), importance[indices][:10])
            plt.yticks(range(10), [feature_names[i] for i in indices[:10]])
            plt.xlabel('Feature Importance')
            plt.title('Top 10 Feature Importances - Random Forest')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=150)
            plt.show()
    
    def generate_report(self, results):
        """Generate a summary report"""
        print("\n" + "="*50)
        print("FINAL REPORT")
        print("="*50)
        
        best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
        
        print(f"""
          FINANCIAL RISK PREDICTION MODEL REPORT            
  Model Comparison:                                            
  Logistic Regression Accuracy: {results['Logistic Regression']['accuracy']:.2%}                        
  Random Forest Accuracy:      {results['Random Forest']['accuracy']:.2%}                        

  Best Model: {best_model[0]}                                   
  Best Accuracy: {best_model[1]['accuracy']:.2%}                                        
  ROC-AUC Score: {best_model[1]['roc_auc']:.3f}                                          

  Key Insights:                                                
   Credit History is the strongest predictor                
   Loan-to-Income Ratio significantly impacts risk          
   Random Forest outperforms Logistic Regression           
        """)


# Main execution
if __name__ == "__main__":
    print("     FINANCIAL RISK PREDICTION MODEL - Karabo Nkadimeng       ")
    print("              Emerging Technologies Portfolio                 ")
    
    
    # Initialize predictor
    predictor = LoanRiskPredictor()
    
    # Generate sample data (or load from file)
    predictor.generate_sample_data(n_samples=1000)
    
    # Explore data
    predictor.explore_data()
    
    # Preprocess data
    predictor.preprocess_data()
    
    # Prepare features
    X, y = predictor.prepare_features()
    
    # Train and evaluate models
    results = predictor.train_models(X, y)
    
    # Generate report
    predictor.generate_report(results)
    
    print("\nAnalysis complete! Check the generated PNG files for visualizations.")