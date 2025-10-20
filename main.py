import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import TravelDataPreprocessor
from src.prediction_models import TouristFlowPredictor, BudgetPredictor, DestinationRecommender, MultiModalTripPlanner, BookingTimePredictor
from src.config import config

class TravelAIPlatform:
    def __init__(self):
        self.preprocessor = None
        self.flow_predictor = None
        self.budget_predictor = None
        self.destination_recommender = None
        self.trip_planner = None
        self.booking_predictor = None
        self.processed_data = None
        
    def initialize(self):
        """Initialize the complete platform"""
        print("🚀 Initializing Travel AI Platform...")
        
        try:
            # Initialize preprocessor and process data
            self.preprocessor = TravelDataPreprocessor()
            df = self.preprocessor.load_data()
            self.processed_data = self.preprocessor.preprocess(df)
            
            # Initialize all predictors
            self.flow_predictor = TouristFlowPredictor()
            self.budget_predictor = BudgetPredictor()
            self.destination_recommender = DestinationRecommender()
            self.trip_planner = MultiModalTripPlanner()
            self.booking_predictor = BookingTimePredictor()
            
            # Train models and load data
            self._train_models()
            
            print("✅ Travel AI Platform initialized successfully!")
            
        except FileNotFoundError as e:
            print(f"❌ Data file not found: {e}")
            print("Please make sure your travel_data.csv is in the data/raw/ folder")
            raise
        except Exception as e:
            print(f"❌ Error initializing platform: {e}")
            raise
    
    def _train_models(self):
        """Train all models with actual data learning"""
        print("Training models with dataset learning...")
        
        # Train tourist flow model with preprocessor
        X_flow, y_flow = self.flow_predictor.prepare_features(self.processed_data)
        self.flow_predictor.train(X_flow, y_flow, self.preprocessor)
        
        # Train budget model with preprocessor  
        X_budget, y_budget = self.budget_predictor.prepare_features(self.processed_data)
        self.budget_predictor.train(X_budget, y_budget, self.preprocessor)
        
        # Initialize destination recommender with data (already data-driven)
        self.destination_recommender.load_data(self.processed_data)
        
        print("All models trained successfully with data learning!")
    
    def demo_features(self):
        """Demonstrate all platform features"""
        print("\n" + "="*60)
        print("🎯 PLATFORM FEATURES DEMONSTRATION")
        print("="*60)
        
        # Demo Tourist Flow Prediction
        print("\n1. TOURIST FLOW PREDICTION")
        print("-" * 30)
        # Simulate some predictions
        print("Feature: Predicts crowd levels and visitor numbers")
        
        # Demo Budget Prediction
        print("\n2. BUDGET PREDICTION")
        print("-" * 30)
        cost = self.budget_predictor.predict_trip_cost('France', 'Cultural', 7, 2, 4)
        print(f"Example: 7-day trip to France for 2 people: ${cost:,.2f}")
        
        # Demo Destination Recommendations
        print("\n3. DESTINATION RECOMMENDATIONS")
        print("-" * 30)
        suggestions = self.destination_recommender.suggest_within_budget(100000, max_results=3)
        print("Budget-friendly destinations:")
        for idx, row in suggestions.iterrows():
            print(f"  - {row['Location']}, {row['Country']} (${row['Revenue']:,.2f})")
        
        # Demo Multi-Modal Trip Planning
        print("\n4. MULTI-MODAL TRIP PLANNING")
        print("-" * 30)
        route = self.trip_planner.calculate_route(300, ['bus', 'train'])
        print(f"300km trip using {', '.join(route['modes_used'])}:")
        print(f"  Cost: ${route['total_cost']}, Time: {route['total_time']} hours")
        
        # Demo Booking Time Prediction
        print("\n5. BOOKING TIME PREDICTION")
        print("-" * 30)
        from datetime import datetime, timedelta
        future_date = (datetime.now() + timedelta(days=75)).strftime('%Y-%m-%d')
        booking_advice = self.booking_predictor.suggest_booking_window('Paris', future_date)
        print(f"Travel date: {future_date}")
        print(f"Recommendation: {booking_advice['recommendation']}")
        print(f"Expected price change: {booking_advice['expected_price_change']}")
        
        print("\n" + "="*60)
        print("🎉 ALL FEATURES DEMONSTRATED SUCCESSFULLY!")
        print("="*60)

def main():
    try:
        platform = TravelAIPlatform()
        platform.initialize()
        
        # Initialize and run the user interface
        from src.user_interface import TravelAIPlatformUI
        ui = TravelAIPlatformUI(platform)
        ui.display_main_menu()
        
    except Exception as e:
        print(f"❌ Error running the platform: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure travel_data.csv is in data/raw/ folder")
        print("2. Check that the CSV file has the correct columns")
        print("3. Verify file permissions")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()