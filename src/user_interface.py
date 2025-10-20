import pandas as pd
from datetime import datetime, timedelta
import sys
import os

class TravelAIPlatformUI:
    def __init__(self, platform):
        self.platform = platform
        self.countries = ['India', 'USA', 'Brazil', 'France', 'Egypt', 'China', 'Australia']
        self.categories = ['Nature', 'Historical', 'Cultural', 'Beach', 'Adventure', 'Urban']
        
    def display_main_menu(self):
        """Display the main menu"""
        while True:
            print("\n" + "="*60)
            print("🏝️  TRAVEL AI PREDICTION PLATFORM")
            print("="*60)
            print("1. 🎯 Tourist Flow Prediction")
            print("2. 💰 Budget Prediction") 
            print("3. 📍 Destination Suggestions")
            print("4. 🚗 Multi-Modal Trip Planning")
            print("5. 📅 Best Booking Time Prediction")
            print("6. 🎪 Run All Features Demo")
            print("7. 📊 View Data Insights")
            print("8. ❌ Exit")
            print("="*60)
            
            choice = input("Enter your choice (1-8): ").strip()
            
            if choice == '1':
                self.tourist_flow_prediction()
            elif choice == '2':
                self.budget_prediction()
            elif choice == '3':
                self.destination_suggestions()
            elif choice == '4':
                self.multi_modal_trip_planning()
            elif choice == '5':
                self.booking_time_prediction()
            elif choice == '6':
                self.run_complete_demo()
            elif choice == '7':
                self.data_insights()
            elif choice == '8':
                print("Thank you for using Travel AI Platform! 👋")
                break
            else:
                print("❌ Invalid choice. Please enter a number between 1-8.")
    
    def tourist_flow_prediction(self):
        """Get user input for tourist flow prediction using ML model"""
        print("\n" + "🎯 TOURIST FLOW PREDICTION (ML Model)")
        print("-" * 40)
        
        # Get user inputs
        country = self._get_country_input()
        category = self._get_category_input()
        rating = self._get_rating_input()
        accommodation = self._get_accommodation_input()
        seasonality = self._get_seasonality_input()
        
        # Use ML model for prediction
        try:
            prediction = self.platform.flow_predictor.predict_from_features(
                country, category, rating, accommodation, seasonality
            )
            method = "🎯 ML Model"
        except Exception as e:
            print(f"ML prediction failed, using fallback: {e}")
            prediction = self.platform.flow_predictor.predict_simplified(
                country, category, rating, accommodation, seasonality
            )
            method = "📊 Heuristic"
        
        print(f"\n📊 Prediction Results ({method}):")
        print(f"   Destination: {country}, {category}")
        print(f"   Rating: {rating}/5")
        print(f"   Accommodation: {accommodation}")
        print(f"   Seasonality Factor: {seasonality}")
        print(f"   👥 Predicted Tourist Flow: {prediction:,} visitors")
        
        # Data-driven interpretation
        avg_visitors = self.platform.processed_data['Visitors'].mean()
        if prediction > avg_visitors * 1.5:
            crowd_level = "Very High"
        elif prediction > avg_visitors * 1.2:
            crowd_level = "High" 
        elif prediction > avg_visitors * 0.8:
            crowd_level = "Medium"
        elif prediction > avg_visitors * 0.5:
            crowd_level = "Low"
        else:
            crowd_level = "Very Low"
            
        print(f"   📈 Crowd Level: {crowd_level} (compared to dataset average)")
    
    def budget_prediction(self):
        """Get user input for budget prediction"""
        print("\n" + "💰 TRIP BUDGET PREDICTION")
        print("-" * 40)
        
        country = self._get_country_input()
        category = self._get_category_input()
        
        # Get trip details
        try:
            duration = int(input("Enter trip duration (days): "))
            travelers = int(input("Enter number of travelers: "))
            accommodation_quality = self._get_accommodation_quality_input()
        except ValueError:
            print("❌ Please enter valid numbers.")
            return
        
        # Make prediction
        cost = self.platform.budget_predictor.predict_trip_cost(
            country, category, duration, travelers, accommodation_quality
        )
        
        print(f"\n💰 Budget Prediction Results:")
        print(f"   Destination: {country}, {category}")
        print(f"   Duration: {duration} days")
        print(f"   Travelers: {travelers} people")
        print(f"   Accommodation Quality: {accommodation_quality}/5")
        print(f"   💵 Estimated Total Cost: ${cost:,.2f}")
        print(f"   💵 Estimated Daily Cost: ${cost/duration/travelers:,.2f} per person")
    
    def destination_suggestions(self):
        """Get user input for destination suggestions"""
        print("\n" + "📍 DESTINATION SUGGESTIONS")
        print("-" * 40)
        
        try:
            budget = float(input("Enter your budget ($): "))
            print("\nFilter options (press Enter to skip):")
            
            country_filter = input("Preferred country (or leave blank for any): ").strip()
            country_filter = country_filter if country_filter else None
            
            category_filter = input("Preferred category (or leave blank for any): ").strip()
            category_filter = category_filter if category_filter else None
            
            max_results = input("Max results to show (default 10): ").strip()
            max_results = int(max_results) if max_results else 10
            
        except ValueError:
            print("❌ Please enter valid numbers.")
            return
        
        # Get suggestions
        suggestions = self.platform.destination_recommender.suggest_within_budget(
            budget, country_filter, category_filter, max_results
        )
        
        print(f"\n🏆 Top {len(suggestions)} Destinations within ${budget:,}:")
        print("-" * 60)
        
        if suggestions.empty:
            print("❌ No destinations found within your budget. Try increasing your budget.")
            return
        
        for idx, row in suggestions.iterrows():
            print(f"📍 {row['Location']}, {row['Country']}")
            print(f"   Category: {row['Category']}")
            print(f"   Rating: ⭐ {row['Rating']}/5")
            print(f"   Cost: 💵 ${row['Revenue']:,.2f}")
            print(f"   Visitors: 👥 {row['Visitors']:,}")
            print("-" * 40)
    
    def multi_modal_trip_planning(self):
        """Get user input for multi-modal trip planning"""
        print("\n" + "🚗 MULTI-MODAL TRIP PLANNING")
        print("-" * 40)
        
        try:
            distance = float(input("Enter trip distance (km): "))
            
            print("\nAvailable transportation modes:")
            print("1. Bus 🚌")
            print("2. Train 🚆") 
            print("3. Rideshare 🚗")
            print("4. Flight ✈️")
            
            mode_choices = input("Select modes (e.g., '1,2' for bus+train): ").strip().split(',')
            
            modes = []
            for choice in mode_choices:
                if choice.strip() == '1':
                    modes.append('bus')
                elif choice.strip() == '2':
                    modes.append('train')
                elif choice.strip() == '3':
                    modes.append('rideshare')
                elif choice.strip() == '4':
                    modes.append('flight')
            
            if not modes:
                print("❌ Please select at least one transportation mode.")
                return
                
        except ValueError:
            print("❌ Please enter valid numbers.")
            return
        
        # Calculate route
        route = self.platform.trip_planner.calculate_route(distance, modes)
        
        print(f"\n🚗 Trip Planning Results:")
        print(f"   Distance: {route['distance_km']} km")
        print(f"   Modes: {', '.join(route['modes_used'])}")
        print(f"   Total Cost: 💵 ${route['total_cost']}")
        print(f"   Total Time: ⏰ {route['total_time']} hours")
        
        if 'cost_breakdown' in route:
            print(f"   Cost Breakdown:")
            for mode, cost in route['cost_breakdown'].items():
                print(f"     - {mode.capitalize()}: ${cost}")
    
    def booking_time_prediction(self):
        """Get user input for booking time prediction"""
        print("\n" + "📅 BEST BOOKING TIME PREDICTION")
        print("-" * 40)
        
        destination = input("Enter destination: ").strip()
        if not destination:
            destination = "your destination"
        
        try:
            travel_date_str = input("Enter travel date (YYYY-MM-DD): ").strip()
            travel_date = datetime.strptime(travel_date_str, '%Y-%m-%d')
        except ValueError:
            print("❌ Please enter date in YYYY-MM-DD format.")
            return
        
        print("\nDestination type:")
        print("1. Popular 🏙️ (major cities, famous spots)")
        print("2. Moderate 🏞️ (regular destinations)") 
        print("3. Offbeat 🏕️ (less popular locations)")
        
        dest_type_choice = input("Select type (1-3, default 2): ").strip()
        dest_type_map = {'1': 'popular', '2': 'moderate', '3': 'offbeat'}
        dest_type = dest_type_map.get(dest_type_choice, 'moderate')
        
        # Get prediction
        booking_advice = self.platform.booking_predictor.suggest_booking_window(
            destination, travel_date_str, dest_type
        )
        
        print(f"\n📅 Booking Advice for {destination}:")
        print(f"   Travel Date: {booking_advice['travel_date']}")
        print(f"   Season: {booking_advice['season'].capitalize()}")
        print(f"   📢 Recommendation: {booking_advice['recommendation']}")
        print(f"   💰 Expected Price Change: {booking_advice['expected_price_change']}")
        print(f"   📆 Book {booking_advice['ideal_booking_days_before']} days before travel")
        
        # Show price forecast
        forecast = self.platform.booking_predictor.get_price_forecast(destination, travel_date_str)
        if forecast:
            print(f"\n   📈 Price Forecast:")
            for item in forecast[:3]:  # Show top 3
                print(f"     - {item['book_days_before']} days before: {item['price_change']} ({item['recommendation']})")
    
    def run_complete_demo(self):
        """Run the complete demo with user inputs"""
        print("\n" + "🎪 RUNNING COMPLETE DEMONSTRATION")
        print("-" * 40)
        self.platform.demo_features()
        input("\nPress Enter to continue...")
    
    def data_insights(self):
        """Show data insights and statistics"""
        print("\n" + "📊 DATA INSIGHTS")
        print("-" * 40)
        
        df = self.platform.processed_data
        
        print(f"📈 Dataset Overview:")
        print(f"   Total Destinations: {len(df)}")
        print(f"   Countries: {df['Country'].nunique()}")
        print(f"   Categories: {df['Category'].nunique()}")
        
        print(f"\n💰 Price Statistics:")
        print(f"   Average Cost: ${df['Revenue'].mean():,.2f}")
        print(f"   Minimum Cost: ${df['Revenue'].min():,.2f}")
        print(f"   Maximum Cost: ${df['Revenue'].max():,.2f}")
        
        print(f"\n⭐ Rating Statistics:")
        print(f"   Average Rating: {df['Rating'].mean():.2f}/5")
        print(f"   Highest Rated: {df['Rating'].max()}/5")
        print(f"   Lowest Rated: {df['Rating'].min()}/5")
        
        print(f"\n🏆 Top 5 Most Popular Destinations:")
        top_destinations = df.nlargest(5, 'Visitors')[['Location', 'Country', 'Visitors', 'Rating']]
        for idx, row in top_destinations.iterrows():
            print(f"   {row['Location']}, {row['Country']} - {row['Visitors']:,} visitors (⭐ {row['Rating']})")
        
        input("\nPress Enter to continue...")
    
    # Helper methods for input validation
    def _get_country_input(self):
        """Get country input with validation"""
        print("\nAvailable countries:")
        for i, country in enumerate(self.countries, 1):
            print(f"   {i}. {country}")
        
        while True:
            try:
                choice = int(input(f"Select country (1-{len(self.countries)}): "))
                if 1 <= choice <= len(self.countries):
                    return self.countries[choice-1]
                else:
                    print(f"❌ Please enter a number between 1-{len(self.countries)}")
            except ValueError:
                print("❌ Please enter a valid number.")
    
    def _get_category_input(self):
        """Get category input with validation"""
        print("\nAvailable categories:")
        for i, category in enumerate(self.categories, 1):
            print(f"   {i}. {category}")
        
        while True:
            try:
                choice = int(input(f"Select category (1-{len(self.categories)}): "))
                if 1 <= choice <= len(self.categories):
                    return self.categories[choice-1]
                else:
                    print(f"❌ Please enter a number between 1-{len(self.categories)}")
            except ValueError:
                print("❌ Please enter a valid number.")
    
    def _get_rating_input(self):
        """Get rating input with validation"""
        while True:
            try:
                rating = float(input("Enter destination rating (1-5): "))
                if 1 <= rating <= 5:
                    return rating
                else:
                    print("❌ Please enter a rating between 1-5")
            except ValueError:
                print("❌ Please enter a valid number.")
    
    def _get_accommodation_input(self):
        """Get accommodation availability input"""
        while True:
            accommodation = input("Accommodation available? (yes/no): ").strip().lower()
            if accommodation in ['yes', 'y']:
                return 'Yes'
            elif accommodation in ['no', 'n']:
                return 'No'
            else:
                print("❌ Please enter 'yes' or 'no'")
    
    def _get_seasonality_input(self):
        """Get seasonality factor input"""
        while True:
            try:
                factor = float(input("Seasonality factor (0.5=low season, 2.0=peak season): "))
                if 0.5 <= factor <= 2.0:
                    return factor
                else:
                    print("❌ Please enter a value between 0.5-2.0")
            except ValueError:
                print("❌ Please enter a valid number.")
    
    def _get_accommodation_quality_input(self):
        """Get accommodation quality input"""
        while True:
            try:
                quality = int(input("Accommodation quality (1=budget, 5=luxury): "))
                if 1 <= quality <= 5:
                    return quality
                else:
                    print("❌ Please enter a value between 1-5")
            except ValueError:
                print("❌ Please enter a valid number.")