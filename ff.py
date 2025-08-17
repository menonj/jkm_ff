import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import json
from dataclasses import dataclass
from pulp import *
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

@dataclass
class Player:
    """Player data structure"""
    name: str
    position: str
    team: str
    salary: int
    projected_points: float
    actual_points: Optional[float] = None

class FantasyFootballPredictor:
    """Main prediction system for fantasy football"""
    
    def __init__(self):
        self.models = {
            'QB': None,
            'RB': None, 
            'WR': None,
            'TE': None,
            'K': None,
            'DST': None
        }
        self.scalers = {pos: StandardScaler() for pos in self.models.keys()}
        self.feature_columns = {}
        
    def create_features(self, df: pd.DataFrame, position: str) -> pd.DataFrame:
        """Create features for prediction models"""
        features_df = df.copy()
        
        # Sort by player and date for time-based features
        features_df = features_df.sort_values(['player_name', 'game_date'])
        
        # Rolling averages (last 3, 5, 10 games)
        for window in [3, 5, 10]:
            features_df[f'points_avg_{window}'] = features_df.groupby('player_name')['fantasy_points'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean().shift(1)
            )
            
            if position != 'DST':
                features_df[f'touches_avg_{window}'] = features_df.groupby('player_name')['touches'].transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean().shift(1)
                )
        
        # Recent form (last 3 games vs season average)
        features_df['recent_form'] = (
            features_df['points_avg_3'] - features_df['points_avg_10']
        ).fillna(0)
        
        # Opponent strength (average points allowed to position)
        opp_avg = features_df.groupby(['opponent', 'season'])['fantasy_points'].mean()
        features_df['opp_points_allowed'] = features_df.apply(
            lambda row: opp_avg.get((row['opponent'], row['season']), 
                                  features_df['fantasy_points'].mean()), axis=1
        )
        
        # Home/away indicator
        features_df['is_home'] = (features_df['home_team'] == features_df['team']).astype(int)
        
        # Weather features (for outdoor positions)
        if position in ['QB', 'RB', 'WR', 'K']:
            features_df['bad_weather'] = (
                (features_df['temperature'] < 35) | 
                (features_df['wind_speed'] > 15) |
                (features_df['precipitation'] > 0.1)
            ).astype(int)
        
        # Season timing features
        features_df['week_num'] = pd.to_numeric(features_df['week'], errors='coerce')
        features_df['is_playoff_push'] = (features_df['week_num'] >= 14).astype(int)
        
        # Team performance features
        features_df['team_total_implied'] = features_df['team_total']
        features_df['game_total_implied'] = features_df['game_total']
        features_df['spread'] = features_df['point_spread']
        
        # Position-specific features
        if position == 'QB':
            features_df['pass_attempts_avg'] = features_df.groupby('player_name')['pass_attempts'].transform(
                lambda x: x.rolling(window=5, min_periods=1).mean().shift(1)
            )
            features_df['red_zone_looks_avg'] = features_df.groupby('player_name')['red_zone_targets'].transform(
                lambda x: x.rolling(window=5, min_periods=1).mean().shift(1)
            )
            
        elif position in ['RB', 'WR', 'TE']:
            features_df['target_share_avg'] = features_df.groupby('player_name')['target_share'].transform(
                lambda x: x.rolling(window=5, min_periods=1).mean().shift(1)
            )
            features_df['red_zone_share_avg'] = features_df.groupby('player_name')['red_zone_share'].transform(
                lambda x: x.rolling(window=5, min_periods=1).mean().shift(1)
            )
        
        # Fill missing values
        numeric_columns = features_df.select_dtypes(include=[np.number]).columns
        features_df[numeric_columns] = features_df[numeric_columns].fillna(0)
        
        return features_df
    
    def select_features(self, df: pd.DataFrame, position: str) -> List[str]:
        """Select relevant features for each position"""
        base_features = [
            'points_avg_3', 'points_avg_5', 'points_avg_10',
            'recent_form', 'opp_points_allowed', 'is_home',
            'week_num', 'is_playoff_push', 
            'team_total_implied', 'game_total_implied', 'spread'
        ]
        
        if position != 'DST':
            base_features.extend(['touches_avg_3', 'touches_avg_5', 'touches_avg_10'])
            
        if position in ['QB', 'RB', 'WR', 'K']:
            base_features.append('bad_weather')
            
        position_features = {
            'QB': ['pass_attempts_avg', 'red_zone_looks_avg'],
            'RB': ['target_share_avg', 'red_zone_share_avg'],
            'WR': ['target_share_avg', 'red_zone_share_avg'], 
            'TE': ['target_share_avg', 'red_zone_share_avg'],
            'K': [],
            'DST': []
        }
        
        features = base_features + position_features.get(position, [])
        
        # Only return features that exist in the dataframe
        return [f for f in features if f in df.columns]
    
    def train_model(self, df: pd.DataFrame, position: str):
        """Train prediction model for specific position"""
        print(f"Training model for {position}...")
        
        # Create features
        features_df = self.create_features(df, position)
        
        # Select features
        feature_cols = self.select_features(features_df, position)
        self.feature_columns[position] = feature_cols
        
        # Prepare data
        X = features_df[feature_cols].fillna(0)
        y = features_df['fantasy_points']
        
        # Remove rows where target is missing
        mask = ~y.isna()
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            print(f"No data available for {position}")
            return
            
        # Scale features
        X_scaled = self.scalers[position].fit_transform(X)
        
        # Use ensemble of models
        models = [
            RandomForestRegressor(n_estimators=100, random_state=42),
            GradientBoostingRegressor(n_estimators=100, random_state=42),
            LinearRegression()
        ]
        
        # Train ensemble
        trained_models = []
        for model in models:
            model.fit(X_scaled, y)
            trained_models.append(model)
            
        self.models[position] = trained_models
        print(f"Model trained for {position} with {len(X)} samples")
    
    def predict_points(self, df: pd.DataFrame, position: str) -> np.ndarray:
        """Predict fantasy points for players"""
        if self.models[position] is None:
            return np.zeros(len(df))
            
        features_df = self.create_features(df, position)
        feature_cols = self.feature_columns[position]
        
        X = features_df[feature_cols].fillna(0)
        X_scaled = self.scalers[position].transform(X)
        
        # Ensemble prediction (average of all models)
        predictions = []
        for model in self.models[position]:
            pred = model.predict(X_scaled)
            predictions.append(pred)
            
        return np.mean(predictions, axis=0)

class LineupOptimizer:
    """Optimize daily fantasy lineups using linear programming"""
    
    def __init__(self, salary_cap: int = 50000):
        self.salary_cap = salary_cap
        
    def optimize_lineup(self, players: List[Player], 
                       lineup_requirements: Dict[str, int]) -> Dict[str, List[Player]]:
        """
        Optimize lineup using pulp
        
        Default DraftKings requirements:
        {'QB': 1, 'RB': 2, 'WR': 3, 'TE': 1, 'FLEX': 1, 'DST': 1}
        """
        
        # Create optimization problem
        prob = LpProblem("Fantasy_Lineup", LpMaximize)
        
        # Create binary variables for each player
        player_vars = {}
        for i, player in enumerate(players):
            player_vars[i] = LpVariable(f"player_{i}", cat='Binary')
        
        # Objective function: maximize projected points
        prob += lpSum([player_vars[i] * players[i].projected_points 
                      for i in range(len(players))])
        
        # Salary constraint
        prob += lpSum([player_vars[i] * players[i].salary 
                      for i in range(len(players))]) <= self.salary_cap
        
        # Position constraints
        positions = ['QB', 'RB', 'WR', 'TE', 'K', 'DST']
        
        for pos in positions:
            if pos in lineup_requirements:
                prob += lpSum([player_vars[i] for i, player in enumerate(players) 
                              if player.position == pos]) == lineup_requirements[pos]
        
        # FLEX constraint (RB, WR, or TE)
        if 'FLEX' in lineup_requirements:
            prob += lpSum([player_vars[i] for i, player in enumerate(players) 
                          if player.position in ['RB', 'WR', 'TE']]) >= (
                lineup_requirements.get('RB', 0) + 
                lineup_requirements.get('WR', 0) + 
                lineup_requirements.get('TE', 0) + 
                lineup_requirements.get('FLEX', 0)
            )
        
        # Solve the problem
        prob.solve(PULP_CBC_CMD(msg=0))
        
        # Extract optimal lineup
        optimal_lineup = {}
        selected_players = []
        
        for i, player in enumerate(players):
            if player_vars[i].value() == 1:
                selected_players.append(player)
                
        # Organize by position
        for pos in positions + ['FLEX']:
            optimal_lineup[pos] = []
            
        for player in selected_players:
            optimal_lineup[player.position].append(player)
            
        return optimal_lineup, selected_players

class FantasyFootballBacktester:
    """Backtest the prediction system"""
    
    def __init__(self, predictor: FantasyFootballPredictor, optimizer: LineupOptimizer):
        self.predictor = predictor
        self.optimizer = optimizer
        self.results = []
        
    def backtest_season(self, df: pd.DataFrame, season: int, 
                       start_week: int = 1, end_week: int = 17) -> Dict:
        """Run backtest for a full season"""
        
        season_results = {
            'season': season,
            'weekly_results': [],
            'total_lineups': 0,
            'total_actual_points': 0,
            'total_predicted_points': 0,
            'mae_by_position': {},
            'rmse_by_position': {}
        }
        
        for week in range(start_week, end_week + 1):
            print(f"Backtesting Season {season}, Week {week}...")
            
            # Get training data (all previous data)
            train_cutoff = pd.Timestamp(f"{season}-01-01") + timedelta(weeks=week-1)
            train_data = df[df['game_date'] < train_cutoff].copy()
            
            # Get current week data for prediction
            week_data = df[(df['season'] == season) & (df['week'] == week)].copy()
            
            if len(week_data) == 0:
                continue
                
            # Train models on available data
            positions = ['QB', 'RB', 'WR', 'TE', 'K', 'DST']
            
            for pos in positions:
                pos_train_data = train_data[train_data['position'] == pos]
                if len(pos_train_data) > 50:  # Minimum samples for training
                    self.predictor.train_model(pos_train_data, pos)
            
            # Make predictions for current week
            week_predictions = {}
            week_errors = {}
            
            for pos in positions:
                pos_week_data = week_data[week_data['position'] == pos].copy()
                if len(pos_week_data) > 0:
                    predictions = self.predictor.predict_points(pos_week_data, pos)
                    pos_week_data['predicted_points'] = predictions
                    week_predictions[pos] = pos_week_data
                    
                    # Calculate errors if actual points available
                    if 'fantasy_points' in pos_week_data.columns:
                        actual = pos_week_data['fantasy_points'].fillna(0)
                        pred = pos_week_data['predicted_points'].fillna(0)
                        week_errors[pos] = {
                            'mae': mean_absolute_error(actual, pred),
                            'rmse': np.sqrt(mean_squared_error(actual, pred))
                        }
            
            # Create player objects for optimization
            players = []
            for pos, pos_data in week_predictions.items():
                for _, row in pos_data.iterrows():
                    player = Player(
                        name=row['player_name'],
                        position=pos,
                        team=row['team'],
                        salary=row.get('salary', 5000),  # Default salary if missing
                        projected_points=row['predicted_points'],
                        actual_points=row.get('fantasy_points', 0)
                    )
                    players.append(player)
            
            if len(players) < 9:  # Not enough players for a lineup
                continue
                
            # Optimize lineup
            lineup_requirements = {'QB': 1, 'RB': 2, 'WR': 3, 'TE': 1, 'K': 1, 'DST': 1}
            
            try:
                optimal_lineup, selected_players = self.optimizer.optimize_lineup(
                    players, lineup_requirements
                )
                
                # Calculate results
                total_salary = sum(p.salary for p in selected_players)
                predicted_points = sum(p.projected_points for p in selected_players)
                actual_points = sum(p.actual_points for p in selected_players if p.actual_points)
                
                week_result = {
                    'week': week,
                    'lineup': selected_players,
                    'total_salary': total_salary,
                    'predicted_points': predicted_points,
                    'actual_points': actual_points,
                    'prediction_error': abs(predicted_points - actual_points),
                    'position_errors': week_errors
                }
                
                season_results['weekly_results'].append(week_result)
                season_results['total_lineups'] += 1
                season_results['total_actual_points'] += actual_points
                season_results['total_predicted_points'] += predicted_points
                
            except Exception as e:
                print(f"Could not optimize lineup for week {week}: {e}")
                continue
        
        # Calculate season-level metrics
        if season_results['total_lineups'] > 0:
            season_results['avg_actual_points'] = (
                season_results['total_actual_points'] / season_results['total_lineups']
            )
            season_results['avg_predicted_points'] = (
                season_results['total_predicted_points'] / season_results['total_lineups']
            )
            season_results['overall_mae'] = np.mean([
                wr['prediction_error'] for wr in season_results['weekly_results']
            ])
        
        self.results.append(season_results)
        return season_results
    
    def generate_report(self) -> str:
        """Generate backtest report"""
        if not self.results:
            return "No backtest results available"
            
        report = "FANTASY FOOTBALL PREDICTION SYSTEM - BACKTEST REPORT\n"
        report += "=" * 55 + "\n\n"
        
        for result in self.results:
            season = result['season']
            report += f"Season {season} Results:\n"
            report += f"- Weeks analyzed: {result['total_lineups']}\n"
            report += f"- Average actual points per lineup: {result.get('avg_actual_points', 0):.2f}\n"
            report += f"- Average predicted points per lineup: {result.get('avg_predicted_points', 0):.2f}\n"
            report += f"- Overall prediction MAE: {result.get('overall_mae', 0):.2f}\n\n"
            
            # Best and worst weeks
            if result['weekly_results']:
                best_week = max(result['weekly_results'], key=lambda x: x['actual_points'])
                worst_week = min(result['weekly_results'], key=lambda x: x['actual_points'])
                
                report += f"- Best week: Week {best_week['week']} ({best_week['actual_points']:.1f} points)\n"
                report += f"- Worst week: Week {worst_week['week']} ({worst_week['actual_points']:.1f} points)\n\n"
        
        return report

def generate_sample_data() -> pd.DataFrame:
    """Generate sample fantasy football data for testing"""
    np.random.seed(42)
    
    # Sample players by position
    players_data = {
        'QB': ['Mahomes', 'Allen', 'Herbert', 'Burrow', 'Jackson'],
        'RB': ['McCaffrey', 'Henry', 'Cook', 'Kamara', 'Jones', 'Taylor', 'Chubb', 'Mixon'],
        'WR': ['Adams', 'Hill', 'Hopkins', 'Jefferson', 'Chase', 'Diggs', 'Evans', 'Brown'],
        'TE': ['Kelce', 'Andrews', 'Waller', 'Kittle', 'Gronk'],
        'K': ['Tucker', 'Butker', 'Boswell', 'McManus'],
        'DST': ['Bills', 'Steelers', 'Rams', '49ers']
    }
    
    teams = ['KC', 'BUF', 'LAC', 'CIN', 'BAL', 'CAR', 'TEN', 'MIN', 'NO', 'GB', 
             'IND', 'CLE', 'LV', 'TB', 'MIA', 'ARI']
    
    data = []
    
    # Generate data for 2019-2022 seasons
    for season in [2019, 2020, 2021, 2022]:
        for week in range(1, 18):
            for position, player_list in players_data.items():
                for player in player_list:
                    
                    # Base fantasy points by position
                    if position == 'QB':
                        base_points = np.random.normal(18, 6)
                        salary = np.random.normal(7500, 1000)
                        touches = np.random.normal(35, 8)  # Pass attempts
                        pass_attempts = touches
                        red_zone_targets = np.random.normal(2, 1)
                    elif position == 'RB':
                        base_points = np.random.normal(12, 5)
                        salary = np.random.normal(6500, 1500)
                        touches = np.random.normal(15, 6)
                        pass_attempts = 0
                        red_zone_targets = np.random.normal(1, 0.5)
                    elif position == 'WR':
                        base_points = np.random.normal(10, 5)
                        salary = np.random.normal(6000, 1200)
                        touches = np.random.normal(6, 3)  # Targets
                        pass_attempts = 0
                        red_zone_targets = np.random.normal(1.5, 0.7)
                    elif position == 'TE':
                        base_points = np.random.normal(8, 4)
                        salary = np.random.normal(5000, 1000)
                        touches = np.random.normal(5, 2)
                        pass_attempts = 0
                        red_zone_targets = np.random.normal(1, 0.5)
                    elif position == 'K':
                        base_points = np.random.normal(7, 3)
                        salary = np.random.normal(4500, 500)
                        touches = np.random.normal(2, 1)  # FG attempts
                        pass_attempts = 0
                        red_zone_targets = 0
                    else:  # DST
                        base_points = np.random.normal(8, 4)
                        salary = np.random.normal(4000, 800)
                        touches = 0
                        pass_attempts = 0
                        red_zone_targets = 0
                    
                    team = np.random.choice(teams)
                    opponent = np.random.choice([t for t in teams if t != team])
                    
                    row = {
                        'player_name': player,
                        'position': position,
                        'team': team,
                        'opponent': opponent,
                        'season': season,
                        'week': week,
                        'game_date': pd.Timestamp(f"{season}-09-01") + timedelta(weeks=week-1),
                        'home_team': team if np.random.random() > 0.5 else opponent,
                        'fantasy_points': max(0, base_points),
                        'salary': int(max(3000, salary)),
                        'touches': max(0, touches),
                        'pass_attempts': max(0, pass_attempts),
                        'red_zone_targets': max(0, red_zone_targets),
                        'target_share': np.random.normal(0.15, 0.05) if position in ['RB', 'WR', 'TE'] else 0,
                        'red_zone_share': np.random.normal(0.1, 0.03) if position in ['RB', 'WR', 'TE'] else 0,
                        'temperature': np.random.normal(65, 15),
                        'wind_speed': np.random.normal(8, 4),
                        'precipitation': np.random.exponential(0.1),
                        'team_total': np.random.normal(24, 6),
                        'game_total': np.random.normal(48, 8),
                        'point_spread': np.random.normal(0, 6)
                    }
                    
                    data.append(row)
    
    return pd.DataFrame(data)

# Main execution example
if __name__ == "__main__":
    print("Generating sample data...")
    df = generate_sample_data()
    print(f"Generated {len(df)} rows of sample data")
    
    # Initialize system components
    predictor = FantasyFootballPredictor()
    optimizer = LineupOptimizer(salary_cap=50000)
    backtester = FantasyFootballBacktester(predictor, optimizer)
    
    # Run backtest for 2021 and 2022 seasons
    print("\nStarting backtest...")
    for season in [2021, 2022]:
        result = backtester.backtest_season(df, season, start_week=1, end_week=10)
        print(f"Completed backtest for {season} season")
    
    # Generate and display report
    print("\n" + backtester.generate_report())
    
    print("Backtest completed! The system is ready for real data integration.")
    print("\nNext steps:")
    print("1. Replace sample data with real NFL/fantasy data")
    print("2. Add more sophisticated features (weather, injuries, etc.)")
    print("3. Experiment with different ML models and hyperparameters")
    print("4. Implement real-time data feeds")
    print("5. Add portfolio optimization for multiple contest entries")