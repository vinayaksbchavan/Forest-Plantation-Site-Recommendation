import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, classification_report
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# Tree Species Recommendation Function
# def recommend_species(row):
#     species = []

#     if row.get("elevation", 0) > 2000:
#         species += ["Deodar", "Pine"]

#     if 800 <= row.get("elevation", 0) <= 2000 and row.get("organic_carbon", 0) > 8:
#         species += ["Teak", "Sal"]

#     if row.get("village_distance_km", 10) < 2:
#         species += ["Mango", "Guava", "Neem"]

#     forest_cover = row.get("open_forest_pct", 0) + row.get("moderate_dense_forest_pct", 0)
#     if forest_cover > 60:
#         species += ["Bamboo", "Native Mixed Species"]

#     if len(species) == 0:
#         species = ["Local Native Species"]

#     return ", ".join(set(species))

# def recommend_species(row):
#     elevation = row.get("elevation", 0)
#     soil = row.get("soil_depth", 0)
#     carbon = row.get("organic_carbon", 0)
#     village = row.get("village_distance_km", 10)
#     forest = row.get("open_forest_pct", 0) + row.get("moderate_dense_forest_pct", 0)

#     # Priority-based rules (one main recommendation)
#     if elevation > 2200:
#         return "Deodar, Pine"

#     if elevation > 1500 and carbon > 10:
#         return "Teak, Sal"

#     if village < 1.5:
#         return "Mango, Guava, Neem"

#     if forest > 65 and soil > 80:
#         return "Bamboo, Native Mixed Species"

#     if soil > 90:
#         return "Bamboo, Agroforestry Species"

#     return "Local Native Species"

def calculate_landslide_risk(row):
    """
    Calculate landslide risk based on slope and precipitation.
    Returns 'High' if slope > 35 and precipitation is high (> 1000mm), otherwise 'Low'.
    """
    slope = row.get("slope", 0)
    precipitation = row.get("precipitation", 0)
    
    if slope > 35 and precipitation > 1000:
        return "High"
    return "Low"


def calculate_human_disturbance_risk(row):
    """
    Calculate human disturbance risk based on village distance and road density.
    Returns 'High' if village_distance_km < 2 and road_density is high (> 2), otherwise 'Low'.
    """
    village_distance = row.get("village_distance_km", 10)
    road_density = row.get("road_density", 0)
    
    if village_distance < 2 and road_density > 2:
        return "High"
    return "Low"


def recommend_species(row):
    """
    Recommend tree species groups based on ecological zoning logic.
    Uses elevation, forest cover, soil depth, and village distance.
    Returns species groups (not single species).
    """
    elevation = row.get("elevation", 0)
    soil = row.get("soil_depth", 0)
    village = row.get("village_distance_km", 10)
    forest = (
        row.get("open_forest_pct", 0)
        + row.get("moderate_dense_forest_pct", 0)
        + row.get("very_dense_forest_pct", 0)
    )

    # Priority-based ecological zoning logic
    
    # 1. Alpine/High-mountain species group (elevation > 2500m)
    if elevation > 2500:
        return "Alpine Species"

    # 2. Social forestry species (near villages, < 2km)
    if village < 2:
        return "Social Forestry Species"

    # 3. Mid-hill timber species (1500-2500m elevation)
    if 1500 <= elevation <= 2500 and soil >= 80:
        return "Mid-hill Timber Species"

    # 4. Enrichment plantation species (high forest cover + good soil)
    if forest > 70 and soil > 100:
        return "Enrichment Plantation Species"

    # 5. Soil restoration species (degraded soil, low forest cover)
    if soil < 70 or forest < 30:
        return "Soil Restoration Species"

    # 6. Default for mid-elevation with moderate conditions
    if 1000 <= elevation < 1500:
        return "Mid-hill Timber Species"

    # 7. Low elevation general species
    if elevation < 1000:
        return "Lowland Mixed Species"

    return "Local Native Species"




class PlantationSiteRecommender:
    """
    Tree Plantation Site Recommendation System using Algorithm Fusion
    Based on the ePSA methodology from the research paper
    """

    def __init__(self, expert_weight: float = 0.9, ml_weight: float = 0.1):
        """
        Initialize the recommendation system

        Args:
            expert_weight: Weight for expert/theory-based rules (default: 0.9)
            ml_weight: Weight for ML model predictions (default: 0.1)
        """
        self.expert_weight = expert_weight
        self.ml_weight = ml_weight
        self.ml_model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.performance_metrics = {}
        # Survival probability model
        self.survival_model = None
        self.survival_scaler = StandardScaler()
        self.survival_feature_columns = []

    def create_sample_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """
        Create sample dataset mimicking the ePSA features
        In practice, this would be replaced with actual satellite and survey data
        """
        np.random.seed(42)

        # Biophysical features
        elevation = np.random.normal(1800, 600, n_samples)
        slope = np.random.exponential(15, n_samples)
        aspect = np.random.uniform(0, 360, n_samples)

        # Soil features
        soil_depth = np.random.gamma(2, 50, n_samples)
        organic_carbon = np.random.gamma(2, 8, n_samples)
        ph_level = np.random.normal(6.5, 1.2, n_samples)

        # Forest cover features (percentages)
        open_forest = np.random.beta(2, 5, n_samples) * 100
        moderate_dense_forest = np.random.beta(2, 3, n_samples) * 100
        very_dense_forest = np.random.beta(1, 8, n_samples) * 100
        non_forest = 100 - (open_forest + moderate_dense_forest + very_dense_forest)
        non_forest = np.clip(non_forest, 0, 100)

        # Social features
        village_distance = np.random.exponential(3, n_samples)
        population_density = np.random.gamma(1.5, 200, n_samples)
        road_density = np.random.gamma(1, 2, n_samples)

        # Climate features
        temperature = np.random.normal(15, 8, n_samples)
        precipitation = np.random.gamma(2, 500, n_samples)

        # Forest cover changes (2015-2019 as example)
        forest_change = np.random.normal(0, 5, n_samples)

        # Create tree cover loss target (for ML model)
        # Simplified logic: higher probability of loss with certain conditions
        loss_probability = (
                (elevation > 2500) * 0.3 +
                (slope > 45) * 0.2 +
                (village_distance < 1) * 0.25 +
                (non_forest > 70) * 0.3 +
                np.random.random(n_samples) * 0.2
        )
        tree_cover_loss = (loss_probability > 0.5).astype(int)

        # Add geographic coordinates for mapping
        latitude = np.random.uniform(31.0, 33.5, n_samples)  # Himachal Pradesh range
        longitude = np.random.uniform(75.5, 79.0, n_samples)

        data = pd.DataFrame({
            'latitude': latitude,
            'longitude': longitude,
            'elevation': elevation,
            'slope': slope,
            'aspect': aspect,
            'soil_depth': soil_depth,
            'organic_carbon': organic_carbon,
            'ph_level': ph_level,
            'open_forest_pct': open_forest,
            'moderate_dense_forest_pct': moderate_dense_forest,
            'very_dense_forest_pct': very_dense_forest,
            'non_forest_pct': non_forest,
            'village_distance_km': village_distance,
            'population_density': population_density,
            'road_density': road_density,
            'temperature': temperature,
            'precipitation': precipitation,
            'forest_change_2015_2019': forest_change,
            'tree_cover_loss': tree_cover_loss
        })

        return data

    def calculate_expert_score(self, data: pd.DataFrame) -> np.ndarray:
        """
        Calculate site suitability score based on expert/theory rules
        Following the ePSA methodology scoring rubric
        """
        scores = np.zeros(len(data))

        # Forest cover contribution (50% weight)
        forest_score = (data['moderate_dense_forest_pct'] + data['open_forest_pct']) / 2
        scores += 0.5 * forest_score

        # Slope score (3% weight)
        slope_score = np.where(data['slope'] <= 30, 1.5,
                               np.where(data['slope'] <= 50, 1.0, 0.5))
        scores += 0.03 * slope_score * 100

        # Aspect score (3% weight)
        # North aspect gets highest score
        aspect_normalized = np.abs(data['aspect'] - 0)  # 0 degrees is north
        aspect_normalized = np.minimum(aspect_normalized, 360 - aspect_normalized)
        aspect_score = np.where(aspect_normalized <= 45, 1.5,
                                np.where(aspect_normalized <= 135, 1.0, 0.5))
        scores += 0.03 * aspect_score * 100

        # Elevation score (3% weight)
        elevation_score = np.where(data['elevation'] <= 1000, 1.2,
                                   np.where(data['elevation'] <= 2000, 0.8,
                                            np.where(data['elevation'] <= 2500, 0.6, 0.4)))
        scores += 0.03 * elevation_score * 100

        # Soil quality scores (4% weight total)
        soil_score = np.where(data['soil_depth'] < 50, 1,
                              np.where(data['soil_depth'] < 100, 2, 3))
        carbon_score = np.where(data['organic_carbon'] <= 5, 0.4,
                                np.where(data['organic_carbon'] <= 15, 0.6, 1.0))
        scores += 0.06 * (soil_score + carbon_score) * 50

        # Village proximity (5% weight)
        village_score = np.where(data['village_distance_km'] < 1, 1,
                                 np.where(data['village_distance_km'] < 3, 2, 3))
        scores += 0.05 * village_score * 100 / 3

        # Forest change trends (remaining weight distributed)
        change_score = np.where(data['forest_change_2015_2019'] > 0, 1.0, 0.5)
        scores += 0.32 * change_score * 100

        return np.clip(scores, 0, 100)

    def train_ml_model(self, data: pd.DataFrame) -> None:
        """
        Train ML model for deforestation prediction
        """
        # Prepare features for ML model (exclude target variable and coordinates)
        feature_cols = [col for col in data.columns if col not in ['tree_cover_loss', 'latitude', 'longitude']]
        X = data[feature_cols]
        y = data['tree_cover_loss']

        # Store feature columns
        self.feature_columns = feature_cols

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train XGBoost model (as per ePSA paper)
        self.ml_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )

        self.ml_model.fit(X_train_scaled, y_train)

        # Evaluate model
        y_pred = self.ml_model.predict(X_test_scaled)
        y_pred_proba = self.ml_model.predict_proba(X_test_scaled)[:, 1]

        # Store performance metrics
        self.performance_metrics = {
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'test_accuracy': self.ml_model.score(X_test_scaled, y_test)
        }

        print("ML Model Performance:")
        print(f"Precision: {self.performance_metrics['precision']:.3f}")
        print(f"Recall: {self.performance_metrics['recall']:.3f}")
        print(f"Test Accuracy: {self.performance_metrics['test_accuracy']:.3f}")
        
        # Also train survival model
        try:
            print("\nTraining survival probability model...")
            self.train_survival_model(data)
        except Exception as e:
            print(f"Warning: Could not train survival model: {str(e)}")

    def predict_ml_suitability(self, data: pd.DataFrame) -> np.ndarray:
        """
        Get ML-based suitability scores
        """
        if self.ml_model is None:
            raise ValueError("ML model not trained. Call train_ml_model first.")

        X = data[self.feature_columns]
        X_scaled = self.scaler.transform(X)

        # Get probability of NO tree cover loss (higher is better for suitability)
        ml_proba = self.ml_model.predict_proba(X_scaled)[:, 0]  # Probability of class 0 (no loss)

        # Convert to 0-100 scale
        return ml_proba * 100

    def train_survival_model(self, data: pd.DataFrame) -> None:
        """
        Train a binary classifier to predict survival probability of plantation success.
        Uses features: soil_depth, organic_carbon, slope, precipitation, temperature,
        forest_change_2015_2019, tree_cover_loss, village_distance_km.
        """
        # Define survival features
        survival_features = [
            'soil_depth', 'organic_carbon', 'slope', 'precipitation',
            'temperature', 'forest_change_2015_2019', 'tree_cover_loss',
            'village_distance_km'
        ]
        
        # Check which features are available
        available_features = [f for f in survival_features if f in data.columns]
        if len(available_features) < 5:
            raise ValueError(f"Insufficient features for survival model. Required: {survival_features}, Available: {list(data.columns)}")
        
        X = data[available_features].fillna(data[available_features].median())
        
        # Create survival target: high survival probability for good conditions
        # Survival is inversely related to tree_cover_loss and positively related to good conditions
        survival_score = (
            (X['soil_depth'] > X['soil_depth'].median()) * 0.2 +
            (X['organic_carbon'] > X['organic_carbon'].median()) * 0.2 +
            (X['slope'] < 35) * 0.15 +
            (X['precipitation'].between(800, 1500)) * 0.15 +
            (X['temperature'].between(10, 25)) * 0.1 +
            (X['forest_change_2015_2019'] > 0) * 0.1 +
            (X['village_distance_km'].between(1, 5)) * 0.1 -
            (data['tree_cover_loss'] == 1) * 0.5 +  # Tree cover loss reduces survival
            np.random.random(len(data)) * 0.2  # Add some randomness
        )
        
        # Convert to binary target (1 = high survival, 0 = low survival)
        y_survival = (survival_score > 0.5).astype(int)
        
        # Store feature columns
        self.survival_feature_columns = available_features
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_survival, test_size=0.2, random_state=42, stratify=y_survival
        )
        
        # Scale features
        X_train_scaled = self.survival_scaler.fit_transform(X_train)
        X_test_scaled = self.survival_scaler.transform(X_test)
        
        # Train XGBoost model for survival prediction
        self.survival_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss'
        )
        
        self.survival_model.fit(X_train_scaled, y_train)
        
        # Evaluate model (optional - can be added to performance metrics)
        test_accuracy = self.survival_model.score(X_test_scaled, y_test)
        print(f"Survival Model Training Accuracy: {test_accuracy:.3f}")

    def predict_survival_probability(self, data: pd.DataFrame) -> np.ndarray:
        """
        Predict survival probability for plantation success.
        Returns probabilities between 0 and 1, which will be converted to percentages (0-100).
        """
        if self.survival_model is None:
            raise ValueError("Survival model not trained. Call train_survival_model first.")
        
        # Use available features
        X = data[self.survival_feature_columns].fillna(data[self.survival_feature_columns].median())
        X_scaled = self.survival_scaler.transform(X)
        
        # Get probability of survival (class 1)
        survival_proba = self.survival_model.predict_proba(X_scaled)[:, 1]
        
        # Return probabilities (will be converted to percentages in calculate_final_suitability)
        return survival_proba

    def calculate_final_suitability(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate final suitability scores using algorithm fusion
        """
        # Get expert scores
        expert_scores = self.calculate_expert_score(data)

        # Get ML scores
        ml_scores = self.predict_ml_suitability(data)

        # Algorithm fusion
        final_scores = (
                self.expert_weight * expert_scores +
                self.ml_weight * ml_scores
        )

        # Classify into categories (as per ePSA paper)
        categories = np.where(final_scores > 70, 'High Suitability',
                              np.where(final_scores > 40, 'Medium Suitability',
                                       np.where(final_scores > 0, 'Low Suitability', 'Largely Unsuitable')))

        results = data.copy()
        results['expert_score'] = expert_scores
        results['ml_score'] = ml_scores
        results['final_score'] = final_scores
        results['suitability_category'] = categories

        # Add species recommendation after calculating final suitability
        results['recommended_species'] = results.apply(recommend_species, axis=1)

        # Add risk alerts
        results['landslide_risk'] = results.apply(calculate_landslide_risk, axis=1)
        results['human_disturbance_risk'] = results.apply(calculate_human_disturbance_risk, axis=1)

        # Add survival probability if survival model is trained
        if self.survival_model is not None:
            survival_proba = self.predict_survival_probability(data)
            # Convert probability (0-1) to percentage (0-100)
            results['survival_probability'] = survival_proba * 100
        else:
            # Set default value if model not trained
            results['survival_probability'] = np.nan

        return results

    def get_performance_benchmarks(self, results: pd.DataFrame) -> Dict:
        """
        Calculate performance benchmarks against ePSA standards
        """
        total_area = len(results)

        # Distribution of suitability categories
        category_dist = results['suitability_category'].value_counts(normalize=True) * 100

        benchmarks = {
            'ml_precision': self.performance_metrics.get('precision', 0),
            'ml_recall': self.performance_metrics.get('recall', 0),
            'ml_accuracy': self.performance_metrics.get('test_accuracy', 0),
            'high_suitable_pct': category_dist.get('High Suitability', 0),
            'medium_suitable_pct': category_dist.get('Medium Suitability', 0),
            'low_suitable_pct': category_dist.get('Low Suitability', 0),
            'largely_unsuitable_pct': category_dist.get('Largely Unsuitable', 0),
            'total_suitable_pct': (
                    category_dist.get('High Suitability', 0) +
                    category_dist.get('Medium Suitability', 0) +
                    category_dist.get('Low Suitability', 0)
            )
        }

        # Compare with ePSA benchmarks
        epsa_benchmarks = {
            'target_precision': 0.63,
            'target_recall': 0.57,
            'target_high_suitable': 1.68,
            'target_medium_suitable': 14.15,
            'target_low_suitable': 15.70,
            'target_total_suitable': 31.53
        }

        benchmarks['epsa_comparison'] = epsa_benchmarks

        return benchmarks

    def plot_performance_analysis(self, results: pd.DataFrame):
        """
        Create visualization of performance metrics
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Suitability distribution
        category_counts = results['suitability_category'].value_counts()
        axes[0, 0].pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%')
        axes[0, 0].set_title('Suitability Category Distribution')

        # Score distributions
        axes[0, 1].hist(results['final_score'], bins=30, alpha=0.7, color='green', label='Final Score')
        axes[0, 1].hist(results['expert_score'], bins=30, alpha=0.7, color='blue', label='Expert Score')
        axes[0, 1].hist(results['ml_score'], bins=30, alpha=0.7, color='red', label='ML Score')
        axes[0, 1].set_xlabel('Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Score Distributions')
        axes[0, 1].legend()

        # Feature importance (if available)
        if hasattr(self.ml_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.ml_model.feature_importances_
            }).sort_values('importance', ascending=True)

            axes[1, 0].barh(importance_df['feature'][-10:], importance_df['importance'][-10:])
            axes[1, 0].set_xlabel('Feature Importance')
            axes[1, 0].set_title('Top 10 Most Important Features')

        # Correlation between expert and ML scores
        axes[1, 1].scatter(results['expert_score'], results['ml_score'], alpha=0.5)
        axes[1, 1].set_xlabel('Expert Score')
        axes[1, 1].set_ylabel('ML Score')
        axes[1, 1].set_title('Expert vs ML Score Correlation')

        plt.tight_layout()
        plt.show()

    def generate_recommendations_report(self, results: pd.DataFrame) -> str:
        """
        Generate a comprehensive recommendations report
        """
        benchmarks = self.get_performance_benchmarks(results)

        report = f"""
        TREE PLANTATION SITE RECOMMENDATION SYSTEM - PERFORMANCE REPORT
        ===============================================================

        ALGORITHM FUSION CONFIGURATION:
        - Expert/Theory Weight: {self.expert_weight * 100:.1f}%
        - ML Model Weight: {self.ml_weight * 100:.1f}%

        MACHINE LEARNING MODEL PERFORMANCE:
        - Precision: {benchmarks['ml_precision']:.3f} (Target: {benchmarks['epsa_comparison']['target_precision']:.3f})
        - Recall: {benchmarks['ml_recall']:.3f} (Target: {benchmarks['epsa_comparison']['target_recall']:.3f})
        - Accuracy: {benchmarks['ml_accuracy']:.3f}

        SITE SUITABILITY DISTRIBUTION:
        - High Suitability: {benchmarks['high_suitable_pct']:.2f}% (Target: {benchmarks['epsa_comparison']['target_high_suitable']:.2f}%)
        - Medium Suitability: {benchmarks['medium_suitable_pct']:.2f}% (Target: {benchmarks['epsa_comparison']['target_medium_suitable']:.2f}%)
        - Low Suitability: {benchmarks['low_suitable_pct']:.2f}% (Target: {benchmarks['epsa_comparison']['target_low_suitable']:.2f}%)
        - Largely Unsuitable: {benchmarks['largely_unsuitable_pct']:.2f}%

        TOTAL SUITABLE AREA: {benchmarks['total_suitable_pct']:.2f}% (Target: {benchmarks['epsa_comparison']['target_total_suitable']:.2f}%)

        PERFORMANCE ASSESSMENT:
        """

        # Performance evaluation
        precision_status = "✓ GOOD" if benchmarks['ml_precision'] >= 0.60 else "✗ NEEDS IMPROVEMENT"
        recall_status = "✓ GOOD" if benchmarks['ml_recall'] >= 0.50 else "✗ NEEDS IMPROVEMENT"
        distribution_diff = abs(
            benchmarks['total_suitable_pct'] - benchmarks['epsa_comparison']['target_total_suitable'])
        distribution_status = "✓ EXCELLENT" if distribution_diff <= 5 else "✗ NEEDS CALIBRATION"

        report += f"""
        - ML Precision: {precision_status}
        - ML Recall: {recall_status}
        - Suitability Distribution: {distribution_status}

        RECOMMENDATIONS FOR IMPROVEMENT:
        """

        if benchmarks['ml_precision'] < 0.60:
            report += "- Improve ML precision by balancing training data and tuning hyperparameters\n"

        if benchmarks['ml_recall'] < 0.50:
            report += "- Address false negatives by adjusting classification threshold\n"

        if distribution_diff > 5:
            report += "- Calibrate expert rules to match regional forest distribution patterns\n"

        if benchmarks['high_suitable_pct'] > 5:
            report += "- Review high suitability criteria - may be too lenient\n"

        report += f"""

        DEPLOYMENT READINESS:
        - System achieves {'ACCEPTABLE' if benchmarks['ml_precision'] >= 0.60 and benchmarks['ml_recall'] >= 0.50 else 'BELOW THRESHOLD'} performance for field deployment
        - Recommend {'PROCEED' if distribution_diff <= 10 else 'ADDITIONAL CALIBRATION'} with pilot testing

        Generated for {len(results):,} analyzed sites.
        """

        return report



# Example usage and demonstration
def main():
    """
    Main function demonstrating the tree plantation recommendation system
    """
    print("Initializing Tree Plantation Site Recommendation System...")
    print("=" * 60)

    # Initialize the system
    recommender = PlantationSiteRecommender(expert_weight=0.9, ml_weight=0.1)

    # Create sample data (in practice, this would be loaded from satellite data)
    print("Loading sample data...")
    data = recommender.create_sample_data(n_samples=15000)
    print(f"Loaded {len(data):,} site records for analysis")

    # Train ML model
    print("\nTraining machine learning model...")
    recommender.train_ml_model(data)

    # Calculate suitability scores
    print("\nCalculating site suitability scores...")
    results = recommender.calculate_final_suitability(data)
    # Species recommendation and risk alerts are now calculated in calculate_final_suitability()


    # Generate performance report
    print("\nGenerating performance report...")
    report = recommender.generate_recommendations_report(results)
    print(report)

    # Create visualizations
    print("\nGenerating performance analysis plots...")
    recommender.plot_performance_analysis(results)

    # Show sample recommendations
    print("\nSample Site Recommendations:")
    print("=" * 40)
    # sample_sites = results.nlargest(10, 'final_score')[
    #     ['elevation', 'slope', 'soil_depth', 'village_distance_km',
    #      'expert_score', 'ml_score', 'final_score', 'suitability_category']
    # ].round(2)
    sample_sites = results.nlargest(10, 'final_score')[
    ['elevation', 'slope', 'soil_depth', 'village_distance_km',
     'expert_score', 'ml_score', 'final_score',
     'suitability_category', 'recommended_species']
    ].round(2)

    print(sample_sites.to_string())

    return recommender, results


if __name__ == "__main__":
    # Run the demonstration
    system, site_results = main()

    # Additional analysis can be performed here
    print(f"\nSystem ready for deployment!")
    print(f"Performance metrics stored in system.performance_metrics")
    print(f"Site recommendations available in site_results DataFrame")