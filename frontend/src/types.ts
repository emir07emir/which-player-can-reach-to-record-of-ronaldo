export interface PlayerInfo {
  player_id: number;
  name: string;
  age: number;
  age_int: number;
  position: string;
  sub_position: string;
  club: string;
  country: string;
  image_url: string;
  market_value_eur: number;
  current_goals: number;
  international_goals: number;
  last_season_goals: number;
  weighted_3yr_g90: number;
  is_active: boolean;
}

export interface SimulationSummary {
  current_goals: number;
  expected_final_goals: number;
  median_final_goals: number;
  p10_final_goals: number;
  p90_final_goals: number;
  p99_final_goals: number;
  expected_added_goals: number;
  prob_reach_991: number;
  prob_reach_1000: number;
  median_age_reaching_991: number | null;
  simulations_run: number;
}

export interface HistoricalPoint {
  age: number;
  historical_goals: number;
}

export interface ProjectedPoint {
  age: number;
  season_label: string;
  mean_goals: number;
  p10_goals: number;
  p50_goals: number;
  p90_goals: number;
}

export interface SeasonBreakdown {
  age: number;
  season_label: string;
  expected_minutes: number;
  expected_club_goals: number;
  expected_intl_goals: number;
  expected_total_season_goals: number;
  active_share_pct: number;
}

export interface PlayerComparison {
  player: PlayerInfo;
  summary: SimulationSummary;
  historical_curve: HistoricalPoint[];
  projected_curve: ProjectedPoint[];
  season_breakdown: SeasonBreakdown[];
}

export interface RonaldoBenchmark {
  player_id: number;
  name: string;
  record_goals: number;
  milestone_1000: number;
  cumulative_by_age: Array<{
    age: number;
    cumulative_goals: number;
  }>;
}

export interface CompareRequestPayload {
  player_ids: number[];
  n_simulations: number;
  retirement_age: number;
  injury_risk_multiplier: number;
  late_career_move: boolean;
  form_multiplier: number;
}

export interface CompareResponse {
  benchmark: RonaldoBenchmark;
  config: Omit<CompareRequestPayload, "player_ids">;
  comparisons: PlayerComparison[];
}

export type LeaderboardEntry = PlayerInfo & SimulationSummary;

export interface HealthResponse {
  status: string;
  total_players: number;
  active_players: number;
  ronaldo_record: number;
  model_metrics: {
    minutes_mae: number;
    minutes_rmse: number;
    g90_mae: number;
    g90_rmse: number;
    combined_goals_mae: number;
    combined_goals_rmse: number;
    attackers_goals_mae: number;
  };
}
