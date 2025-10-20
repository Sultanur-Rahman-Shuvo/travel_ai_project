import yaml
import os

class Config:
    def __init__(self, config_path=None):
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')
        
        self.config_path = config_path
        self.load_config()
    
    def load_config(self):
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as file:
                self.data = yaml.safe_load(file)
        except FileNotFoundError:
            # Create default config if file doesn't exist
            self.data = self._create_default_config()
            self._save_default_config()
    
    def _create_default_config(self):
        """Create default configuration"""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        return {
            'data': {
                'raw_data_path': os.path.join(base_dir, 'data', 'raw', 'travel_data.csv'),
                'processed_path': os.path.join(base_dir, 'data', 'processed')
            },
            'models': {
                'save_path': os.path.join(base_dir, 'models'),
                'tourist_flow_model': 'tourist_flow_model.pkl',
                'budget_model': 'budget_model.pkl',
                'preprocessor': 'preprocessor.pkl'
            },
            'training': {
                'test_size': 0.2,
                'random_state': 42,
                'n_estimators': 100
            },
            'features': {
                'numerical': ['Visitors', 'Rating', 'Revenue'],
                'categorical': ['Country', 'Category', 'Accommodation_Available'],
                'target_flow': 'Visitors',
                'target_budget': 'Revenue'
            },
            'prediction': {
                'default_seasonality': 1.0,
                'default_accommodation_quality': 3
            }
        }
    
    def _save_default_config(self):
        """Save default configuration to file"""
        try:
            with open(self.config_path, 'w') as file:
                yaml.dump(self.data, file, default_flow_style=False)
            print(f"Created default config file: {self.config_path}")
        except Exception as e:
            print(f"Warning: Could not create config file: {e}")
    
    def get(self, key, default=None):
        """Get configuration value using dot notation"""
        keys = key.split('.')
        value = self.data
        try:
            for k in keys:
                value = value.get(k, {})
            return value if value != {} else default
        except AttributeError:
            return default
    
    def get_data_path(self, key):
        """Get data path with proper directory creation"""
        path = self.get(f"data.{key}")
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        return path
    
    def get_model_path(self, key):
        """Get model path with proper directory creation"""
        base_path = self.get("models.save_path")
        filename = self.get(f"models.{key}")
        if base_path and filename:
            full_path = os.path.join(base_path, filename)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            return full_path
        return None

# Global configuration instance
config = Config()