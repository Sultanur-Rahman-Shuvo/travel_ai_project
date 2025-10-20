import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import os
from .config import config

class TravelDataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scalers = {}
        self.feature_columns = []
        self.is_fitted = False
        
    def load_data(self, file_path=None):
        """Load raw data"""
        if file_path is None:
            file_path = config.get_data_path('raw_data_path')
        
        print(f"Loading data from: {file_path}")
        
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        df = pd.read_csv(file_path)
        print(f"Loaded data shape: {df.shape}")
        return df
    
    def preprocess(self, df, save_processed=True):
        """Main preprocessing pipeline"""
        print("Starting data preprocessing...")
        
        # Step 1: Handle missing values
        df_clean = self._handle_missing_values(df)
        
        # Step 2: Feature engineering
        df_features = self._feature_engineering(df_clean)
        
        # Step 3: Encode categorical variables
        df_encoded = self._encode_categorical(df_features)
        
        # Step 4: Scale numerical features
        df_scaled = self._scale_numerical(df_encoded)
        
        # Step 5: Prepare final dataset
        final_df = self._prepare_final_dataset(df_scaled)
        
        if save_processed:
            self._save_processed_data(final_df)
        
        self.is_fitted = True
        print("Data preprocessing completed!")
        return final_df
    
    def _handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        print("Handling missing values...")
        
        # Numerical columns
        numerical_cols = config.get('features.numerical', [])
        for col in numerical_cols:
            if col in df.columns and df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)
                print(f"  Filled missing values in {col} with median")
        
        # Categorical columns
        categorical_cols = config.get('features.categorical', [])
        for col in categorical_cols:
            if col in df.columns and df[col].isnull().any():
                df[col].fillna(df[col].mode()[0], inplace=True)
                print(f"  Filled missing values in {col} with mode")
        
        return df
    
    def _feature_engineering(self, df):
        """Create new features from existing data"""
        print("Creating new features...")
        
        # Popularity score (weighted combination)
        if 'Visitors' in df.columns and 'Rating' in df.columns:
            df['Popularity_Score'] = (
                df['Visitors'] / df['Visitors'].max() * 0.7 + 
                df['Rating'] / df['Rating'].max() * 0.3
            )
        
        # Cost efficiency metrics
        if 'Revenue' in df.columns and 'Visitors' in df.columns:
            df['Cost_Per_Visitor'] = df['Revenue'] / df['Visitors']
            df['Cost_Per_Visitor'] = df['Cost_Per_Visitor'].replace(
                [np.inf, -np.inf], df['Revenue'].median()
            )
        
        # Budget categorization
        if 'Revenue' in df.columns:
            revenue_bins = [0, 100000, 500000, float('inf')]
            revenue_labels = ['Budget', 'Medium', 'Luxury']
            df['Budget_Category'] = pd.cut(
                df['Revenue'], bins=revenue_bins, labels=revenue_labels
            )
        
        # Seasonality simulation
        np.random.seed(config.get('training.random_state'))
        df['Seasonality_Factor'] = np.random.uniform(0.5, 2.0, len(df))
        
        return df
    
    def _encode_categorical(self, df):
        """Encode categorical variables"""
        print("Encoding categorical variables...")
        
        categorical_columns = config.get('features.categorical', []) + ['Budget_Category']
        
        for col in categorical_columns:
            if col in df.columns:
                self.label_encoders[col] = LabelEncoder()
                encoded_col = f"{col}_encoded"
                df[encoded_col] = self.label_encoders[col].fit_transform(df[col])
                print(f"  Encoded {col} -> {encoded_col}")
        
        return df
    
    def _scale_numerical(self, df):
        """Scale numerical features"""
        print("Scaling numerical features...")
        
        numerical_columns = config.get('features.numerical', []) + [
            'Popularity_Score', 'Cost_Per_Visitor', 'Seasonality_Factor'
        ]
        
        for col in numerical_columns:
            if col in df.columns:
                self.scalers[col] = StandardScaler()
                scaled_col = f"{col}_scaled"
                df[scaled_col] = self.scalers[col].fit_transform(df[[col]])
                print(f"  Scaled {col} -> {scaled_col}")
        
        return df
    
    def _prepare_final_dataset(self, df):
        """Prepare final dataset for modeling"""
        # Select relevant columns for modeling
        all_columns = df.columns.tolist()
        feature_columns = [col for col in all_columns if '_encoded' in col or '_scaled' in col]
        self.feature_columns = feature_columns
        
        print(f"Final feature columns: {len(feature_columns)}")
        return df
    
    def _save_processed_data(self, df):
        """Save processed data"""
        processed_path = config.get_data_path('processed_path')
        if processed_path:
            cleaned_file = os.path.join(processed_path, "cleaned_data.csv")
            features_file = os.path.join(processed_path, "features_data.csv")
            
            # Save cleaned data (without scaled/encoded columns)
            original_columns = [col for col in df.columns if not col.endswith(('_encoded', '_scaled'))]
            df[original_columns].to_csv(cleaned_file, index=False)
            
            # Save feature-engineered data
            df.to_csv(features_file, index=False)
            
            print(f"Saved processed data to: {processed_path}")
        else:
            print("Warning: Could not save processed data - path not configured")
    
    def save_preprocessor(self, file_path=None):
        """Save preprocessor object"""
        if file_path is None:
            file_path = config.get_model_path('preprocessor')
        
        if file_path:
            with open(file_path, 'wb') as f:
                pickle.dump(self, f)
            print(f"Preprocessor saved to: {file_path}")
        else:
            print("Warning: Could not save preprocessor - path not configured")
    
    @classmethod
    def load_preprocessor(cls, file_path=None):
        """Load preprocessor object"""
        if file_path is None:
            file_path = config.get_model_path('preprocessor')
        
        if file_path and os.path.exists(file_path):
            with open(file_path, 'rb') as f:
                preprocessor = pickle.load(f)
            print(f"Preprocessor loaded from: {file_path}")
            return preprocessor
        else:
            print(f"Preprocessor file not found: {file_path}")
            return None

def create_sample_data():
    """Create sample data if original file doesn't exist"""
    sample_data = {
        'Location': ['Paris', 'Tokyo', 'New York', 'Sydney', 'Dubai'],
        'Country': ['France', 'Japan', 'USA', 'Australia', 'UAE'],
        'Category': ['Cultural', 'Urban', 'Urban', 'Nature', 'Luxury'],
        'Visitors': [500000, 800000, 900000, 300000, 400000],
        'Rating': [4.5, 4.2, 4.3, 4.7, 4.1],
        'Revenue': [450000, 720000, 950000, 280000, 850000],
        'Accommodation_Available': ['Yes', 'Yes', 'Yes', 'No', 'Yes']
    }
    return pd.DataFrame(sample_data)