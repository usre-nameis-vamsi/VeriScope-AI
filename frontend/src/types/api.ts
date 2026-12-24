export type PredictionLabel = 'TRUE' | 'FALSE' | 'UNCERTAIN';
export type PredictionStatus = 'classified' | 'abstained' | 'invalid_input';
export type ExplanationStatus = 'included' | 'omitted' | 'unavailable';

export interface ProbabilityBreakdown {
  TRUE: number;
  FALSE: number;
}

export interface ExplanationFeatureItem {
  term: string;
  tfidf_weight: number;
  coefficient: number;
  contribution: number;
  direction: 'TRUE' | 'FALSE';
}

export interface ExplanationPayload {
  available: boolean;
  status: ExplanationStatus;
  reason: string | null;
  cleaned_statement: string | null;
  intercept: number | null;
  decision_score: number | null;
  active_feature_count: number;
  low_influence_feature_count: number;
  positive_contributions: ExplanationFeatureItem[];
  negative_contributions: ExplanationFeatureItem[];
  summary: string | null;
  limitation_notice: string | null;
}

export interface ValidationErrorDetail {
  code: string;
  message: string;
}

export interface PredictionResponse {
  status: PredictionStatus;
  prediction: PredictionLabel | null;
  probabilities: ProbabilityBreakdown | null;
  confidence: number | null;
  abstained: boolean;
  abstention_reason: string | null;
  explanation: ExplanationPayload;
  model_version: string;
  disclaimer: string;
  error: ValidationErrorDetail | null;
  analysis_id?: string | null;
  user_id?: string | null;
  persisted?: boolean;
  persistence_error?: string | null;
}

export interface PredictRequest {
  statement: string;
  include_explanation?: boolean;
  abstention_threshold?: number | null;
  top_n_features?: number;
}

export interface BatchPredictRequest {
  statements: unknown[];
  include_explanation?: boolean;
  abstention_threshold?: number | null;
  top_n_features?: number;
}

export interface BatchPredictItem {
  index: number;
  result: PredictionResponse;
}

export interface BatchPredictResponse {
  total_requested: number;
  classified_count: number;
  abstained_count: number;
  invalid_count: number;
  persisted_count?: number;
  model_version: string;
  results: BatchPredictItem[];
  disclaimer: string;
}

export interface HealthResponse {
  status: 'healthy' | 'degraded';
  app_name: string;
  app_version: string;
  model_loaded: boolean;
  model_version: string | null;
  database_configured?: boolean;
  database_connected?: boolean;
  disclaimer: string;
}

export type FeedbackType = 'helpful' | 'not_helpful';

export interface FeedbackCreateRequest {
  feedback_type: FeedbackType;
  comment?: string | null;
}

export interface FeedbackResponse {
  id: string;
  analysis_id: string;
  feedback_type: FeedbackType;
  comment: string | null;
  created_at: string;
}

export interface HistorySummaryItem {
  id: string;
  user_id?: string | null;
  statement: string;
  prediction: PredictionLabel;
  true_probability: number;
  false_probability: number;
  confidence: number;
  abstained: boolean;
  abstention_reason: string | null;
  model_version: string;
  created_at: string;
  feedback_count: number;
}

export interface HistoryDetailResponse {
  id: string;
  user_id?: string | null;
  statement: string;
  prediction: PredictionLabel;
  true_probability: number;
  false_probability: number;
  confidence: number;
  abstained: boolean;
  abstention_reason: string | null;
  model_version: string;
  explanation: ExplanationPayload | null;
  created_at: string;
  feedback_items: FeedbackResponse[];
  disclaimer: string;
}

export interface HistoryListResponse {
  items: HistorySummaryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface DeleteAnalysisResponse {
  deleted: boolean;
  analysis_id: string;
  deletion_policy: string;
}

export interface SplitStats {
  n_samples: number;
  class_counts: {
    FALSE: number;
    TRUE: number;
  };
}

export interface EvaluationMetricsSummary {
  n_samples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_positive: number;
  macro_f1: number;
  weighted_f1: number;
  roc_auc: number | null;
  score_source?: string | null;
  per_class: {
    FALSE: { precision: number; recall: number; f1: number; support: number };
    TRUE: { precision: number; recall: number; f1: number; support: number };
  };
  confusion_matrix: number[][];
  evaluation_note?: string;
}

export interface ModelInfoResponse {
  model_name: string;
  model_version: string;
  algorithm: string;
  dataset_name: string;
  dataset_splits: Record<string, SplitStats>;
  binary_classification_mapping: {
    TRUE: string[];
    FALSE: string[];
  };
  tfidf_configuration: {
    ngram_range: number[];
    min_df: number;
    max_df: number;
    max_features: number;
    sublinear_tf: boolean;
    stop_words_mode: string;
    token_pattern: string;
  };
  validation_metrics: {
    selection_split: string;
    selected_logistic_regression: {
      name: string;
      hyperparameters: Record<string, unknown>;
      metrics: EvaluationMetricsSummary;
    };
    comparison_linear_svm: {
      name: string;
      C: number;
      class_weight: string | null;
      metrics: EvaluationMetricsSummary;
    };
  };
  frozen_test_metrics: EvaluationMetricsSummary;
  known_limitations: string[];
  production_validated: boolean;
  readiness_status: {
    production_validated: boolean;
    recommended_default_abstention_threshold: number;
    status: string;
    note: string;
  };
  disclaimer: string;
}

export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}

export interface UserProfile {
  id: string;
  full_name: string;
  display_name?: string | null;
  email: string;
  avatar_url?: string | null;
  google_avatar_url?: string | null;
  phone_number?: string | null;
  auth_provider?: string;
  email_verified?: boolean;
  has_password?: boolean;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface RegisterRequest {
  full_name: string;
  email: string;
  password: string;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface UserUpdateRequest {
  full_name?: string;
  display_name?: string | null;
  phone_number?: string | null;
  avatar_url?: string | null;
}

export interface PasswordChangeRequest {
  current_password?: string | null;
  new_password: string;
  confirm_password: string;
}

export interface PasswordChangeResponse {
  password_updated: boolean;
  sessions_revoked: boolean;
  message: string;
  access_token: string;
  token_type: 'bearer';
  expires_in: number;
  user: UserProfile;
}

export interface GoogleConfigResponse {
  enabled: boolean;
  client_id: string | null;
  redirect_uri: string | null;
  code_flow_enabled: boolean;
  message: string;
}

export interface GoogleAuthRequest {
  credential?: string;
  code?: string;
  redirect_uri?: string;
}

export interface SupportNoteCreateRequest {
  topic: string;
  message: string;
}

export interface SupportNoteItem {
  id: string;
  user_id: string;
  topic: string;
  message: string;
  created_at: string;
}

export interface SupportNoteListResponse {
  items: SupportNoteItem[];
  total: number;
}

export interface DeleteSupportNoteResponse {
  deleted: boolean;
  note_id: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: 'bearer';
  expires_in: number;
  user: UserProfile;
}

export interface LogoutResponse {
  logged_out: boolean;
  message: string;
}

export type FactCheckVerdict =
  | 'SUPPORTED'
  | 'CONTRADICTED'
  | 'MIXED_EVIDENCE'
  | 'INSUFFICIENT_EVIDENCE';

export type EvidenceClassification =
  | 'SUPPORTING'
  | 'CONTRADICTING'
  | 'NEUTRAL'
  | 'INSUFFICIENT_INFORMATION';

export interface FactCheckAnalyzeRequest {
  text: string;
  include_ml_comparison?: boolean;
  max_claims?: number;
}

export interface EvidenceItem {
  id: string;
  claim_id: string;
  title: string;
  publisher?: string;
  publisher_domain: string;
  normalized_domain?: string;
  url: string;
  excerpt: string;
  publication_date: string | null;
  author?: string | null;
  retrieved_at: string;
  classification: EvidenceClassification;
  directness: 'direct' | 'indirect';
  classification_reason: string;
  relevance_score: number;
  source_tier?: 'primary' | 'secondary';
  official_status?: string;
  source_quality_level?: string;
  source_quality_rationale?: string;
  metadata_completeness?: 'complete' | 'partial' | 'minimal';
  is_syndicated_duplicate?: boolean;
  independence_note?: string | null;
  is_mock: boolean;
  source_metadata: Record<string, unknown>;
}

export interface EvidenceCitation {
  evidence_id: string;
  title: string;
  publisher_domain: string;
  url: string;
  publication_date: string | null;
  classification: EvidenceClassification;
}

export interface ClaimAssessment {
  claim_id: string;
  claim_index: number;
  original_text: string;
  cleaned_claim: string;
  search_query: string;
  verdict: FactCheckVerdict;
  explanation: string;
  evidence_coverage: string;
  supporting_evidence: EvidenceItem[];
  contradicting_evidence: EvidenceItem[];
  neutral_evidence: EvidenceItem[];
  insufficient_evidence: EvidenceItem[];
  primary_sources?: EvidenceItem[];
  secondary_sources?: EvidenceItem[];
  total_source_count?: number;
  unique_publisher_count?: number;
  primary_source_count?: number;
  relevant_primary_source_count?: number;
  secondary_source_count?: number;
  syndicated_duplicate_count?: number;
  primary_source_status?: string;
  primary_source_coverage_note?: string;
  citations: EvidenceCitation[];
  limitations: string[];
}

export interface MLLinguisticSnapshot {
  status: string;
  prediction: string | null;
  probabilities: Record<string, number> | null;
  confidence: number | null;
  abstained: boolean;
  model_version: string;
  separation_notice: string;
}

export interface FactCheckReportResponse {
  report_id: string | null;
  user_id: string | null;
  persisted: boolean;
  persistence_notice: string | null;
  input_text: string;
  overall_verdict: FactCheckVerdict;
  summary: string;
  provider_name: string;
  provider_is_mock: boolean;
  provider_status: string;
  ml_linguistic_assessment: MLLinguisticSnapshot | null;
  claims: ClaimAssessment[];
  limitations: string[];
  created_at: string;
  disclaimer: string;
}

export interface FactCheckHistoryItem {
  id: string;
  user_id: string | null;
  input_text: string;
  overall_verdict: FactCheckVerdict;
  summary: string;
  provider_name: string;
  provider_is_mock: boolean;
  claim_count: number;
  created_at: string;
}

export interface FactCheckHistoryListResponse {
  items: FactCheckHistoryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface DeleteFactCheckReportResponse {
  deleted: boolean;
  report_id: string;
  deletion_policy: string;
}
