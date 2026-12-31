import axios, { AxiosError, AxiosInstance } from 'axios';
import type {
  ApiErrorEnvelope,
  AuthResponse,
  BatchPredictRequest,
  BatchPredictResponse,
  DeleteAnalysisResponse,
  DeleteFactCheckReportResponse,
  DeleteSupportNoteResponse,
  EvidenceBatchRequest,
  EvidenceBatchResponse,
  FactCheckAnalyzeRequest,
  FactCheckHistoryListResponse,
  FactCheckReportResponse,
  FactCheckVerdict,
  FeedbackCreateRequest,
  FeedbackResponse,
  GoogleAuthRequest,
  GoogleConfigResponse,
  HealthResponse,
  HistoryDetailResponse,
  HistoryListResponse,
  LoginRequest,
  LogoutResponse,
  ModelInfoResponse,
  PasswordChangeRequest,
  PasswordChangeResponse,
  PredictionLabel,
  PredictRequest,
  PredictionResponse,
  RegisterRequest,
  SupportNoteCreateRequest,
  SupportNoteItem,
  SupportNoteListResponse,
  UserProfile,
  UserUpdateRequest,
} from '../types/api';

export const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000';
export const DEFAULT_REQUEST_TIMEOUT_MS = 15000;
export const FACT_CHECK_TIMEOUT_MS = 60000;

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (typeof configured === 'string') {
    const trimmed = configured.trim();
    if (trimmed === '/' || trimmed.toLowerCase() === 'same-origin') {
      return '';
    }
    if (trimmed.length > 0) {
      return trimmed.replace(/\/+$/, '');
    }
  }
  return DEFAULT_API_BASE_URL;
}

export function resolveAssetUrl(url: string | null | undefined): string | null {
  const trimmed = url?.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith('/api/')) {
    return `${getApiBaseUrl()}${trimmed}`;
  }
  return trimmed;
}

export class ApiClientError extends Error {
  readonly code: string;
  readonly statusCode: number | null;
  readonly isNetworkError: boolean;
  readonly details?: unknown;

  constructor(
    message: string,
    options: {
      code?: string;
      statusCode?: number | null;
      isNetworkError?: boolean;
      details?: unknown;
    } = {},
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.code = options.code ?? 'API_ERROR';
    this.statusCode = options.statusCode ?? null;
    this.isNetworkError = options.isNetworkError ?? false;
    this.details = options.details;
  }
}

export const AUTH_TOKEN_STORAGE_KEY = 'veriscope_access_token';

function createAxiosInstance(): AxiosInstance {
  const instance = axios.create({
    baseURL: getApiBaseUrl(),
    timeout: DEFAULT_REQUEST_TIMEOUT_MS,
    headers: {
      'Content-Type': 'application/json',
    },
  });

  instance.interceptors.request.use((config) => {
    const existingAuth = config.headers?.Authorization;
    if (!existingAuth && typeof window !== 'undefined') {
      try {
        const storedToken = window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY);
        if (storedToken) {
          config.headers.Authorization = `Bearer ${storedToken}`;
        }
      } catch {
        // Ignore storage read errors in restricted environments.
      }
    }
    return config;
  });

  return instance;
}

export const httpClient: AxiosInstance = createAxiosInstance();

export function setAuthTokenHeader(token: string | null): void {
  if (token) {
    httpClient.defaults.headers.common.Authorization = `Bearer ${token}`;
  } else {
    delete httpClient.defaults.headers.common.Authorization;
  }
}

function normalizeAxiosError(err: unknown): ApiClientError {
  if (err instanceof ApiClientError) {
    return err;
  }
  if (axios.isCancel(err)) {
    return new ApiClientError('Request was cancelled before completion.', {
      code: 'REQUEST_CANCELLED',
      statusCode: null,
      isNetworkError: false,
    });
  }
  if (axios.isAxiosError(err)) {
    const axiosErr = err as AxiosError<ApiErrorEnvelope>;
    if (axiosErr.code === 'ERR_CANCELED') {
      return new ApiClientError('Request was cancelled before completion.', {
        code: 'REQUEST_CANCELLED',
        statusCode: null,
        isNetworkError: false,
      });
    }
    if (!axiosErr.response) {
      if (axiosErr.code === 'ECONNABORTED' || axiosErr.message?.toLowerCase().includes('timeout')) {
        return new ApiClientError(
          'The request timed out while waiting for the server. Live external fact-checking can take longer for multi-claim queries; please retry.',
          {
            code: 'REQUEST_TIMEOUT',
            statusCode: null,
            isNetworkError: true,
          },
        );
      }
      return new ApiClientError(
        'Cannot reach the VeriScope AI backend service. Ensure the FastAPI server is running.',
        {
          code: 'BACKEND_UNAVAILABLE',
          statusCode: null,
          isNetworkError: true,
        },
      );
    }
    const { status, data, headers } = axiosErr.response;
    const envelope = data?.error;
    if (status === 429) {
      const retryRaw = headers?.['retry-after'];
      const retryStr =
        typeof retryRaw === 'string' && retryRaw.trim()
          ? ` Please retry after ${retryRaw.trim()} seconds.`
          : ' Please wait briefly before retrying.';
      const baseMsg =
        envelope && typeof envelope.message === 'string'
          ? envelope.message
          : 'Too many requests sent to VeriScope AI.';
      const fullMsg = baseMsg.toLowerCase().includes('retry') ? baseMsg : `${baseMsg}${retryStr}`;
      return new ApiClientError(fullMsg, {
        code: envelope?.code ?? 'HTTP_429',
        statusCode: 429,
        isNetworkError: false,
        details: envelope?.details ?? data,
      });
    }
    if (envelope && typeof envelope.message === 'string') {
      return new ApiClientError(envelope.message, {
        code: envelope.code ?? `HTTP_${status}`,
        statusCode: status,
        isNetworkError: false,
        details: envelope.details,
      });
    }
    return new ApiClientError(`Request failed with HTTP status ${status}.`, {
      code: `HTTP_${status}`,
      statusCode: status,
      isNetworkError: false,
      details: data,
    });
  }
  return new ApiClientError('An unexpected client error occurred.', {
    code: 'UNEXPECTED_ERROR',
    isNetworkError: false,
  });
}

function assertObject(data: unknown, endpoint: string): Record<string, unknown> {
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new ApiClientError(`Unexpected empty or malformed response from ${endpoint}.`, {
      code: 'INVALID_RESPONSE_SHAPE',
    });
  }
  return data as Record<string, unknown>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  try {
    const response = await httpClient.get<HealthResponse>('/api/v1/health');
    const obj = assertObject(response.data, '/api/v1/health');
    if (typeof obj.status !== 'string' || typeof obj.model_loaded !== 'boolean') {
      throw new ApiClientError('Health response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export interface RequestOptions {
  signal?: AbortSignal;
}

export async function predictStatement(
  payload: PredictRequest,
  options?: RequestOptions,
): Promise<PredictionResponse> {
  try {
    const response = await httpClient.post<PredictionResponse>(
      '/api/v1/predict',
      payload,
      options?.signal ? { signal: options.signal } : undefined,
    );
    const obj = assertObject(response.data, '/api/v1/predict');
    if (typeof obj.status !== 'string' || typeof obj.abstained !== 'boolean' || !obj.explanation) {
      throw new ApiClientError('Prediction response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function predictBatch(
  payload: BatchPredictRequest,
  options?: RequestOptions,
): Promise<BatchPredictResponse> {
  try {
    const response = await httpClient.post<BatchPredictResponse>(
      '/api/v1/predict/batch',
      payload,
      options?.signal ? { signal: options.signal } : undefined,
    );
    const obj = assertObject(response.data, '/api/v1/predict/batch');
    if (!Array.isArray(obj.results) || typeof obj.total_requested !== 'number') {
      throw new ApiClientError('Batch prediction response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  try {
    const response = await httpClient.get<ModelInfoResponse>('/api/v1/model/info');
    const obj = assertObject(response.data, '/api/v1/model/info');
    if (
      typeof obj.model_name !== 'string' ||
      !obj.validation_metrics ||
      !obj.frozen_test_metrics
    ) {
      throw new ApiClientError('Model info response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchHistory(params: {
  page?: number;
  pageSize?: number;
  prediction?: PredictionLabel | '';
  analysisType?: string;
  search?: string;
  dateFrom?: string;
  dateTo?: string;
} = {}): Promise<HistoryListResponse> {
  try {
    const query: Record<string, string | number> = {
      page: params.page ?? 1,
      page_size: params.pageSize ?? 10,
    };
    if (params.prediction) {
      query.prediction = params.prediction;
    }
    if (params.analysisType) {
      query.analysis_type = params.analysisType;
    }
    if (params.search && params.search.trim()) {
      query.search = params.search.trim();
    }
    if (params.dateFrom) {
      query.date_from = params.dateFrom;
    }
    if (params.dateTo) {
      query.date_to = params.dateTo;
    }
    const response = await httpClient.get<HistoryListResponse>('/api/v1/history', {
      params: query,
    });
    const obj = assertObject(response.data, '/api/v1/history');
    if (!Array.isArray(obj.items) || typeof obj.total !== 'number') {
      throw new ApiClientError('History response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchHistoryDetail(analysisId: string): Promise<HistoryDetailResponse> {
  try {
    const response = await httpClient.get<HistoryDetailResponse>(
      `/api/v1/history/${encodeURIComponent(analysisId)}`,
    );
    const obj = assertObject(response.data, `/api/v1/history/${analysisId}`);
    if (typeof obj.id !== 'string' || typeof obj.statement !== 'string') {
      throw new ApiClientError('History detail response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function deleteHistoryItem(analysisId: string): Promise<DeleteAnalysisResponse> {
  try {
    const response = await httpClient.delete<DeleteAnalysisResponse>(
      `/api/v1/history/${encodeURIComponent(analysisId)}`,
    );
    const obj = assertObject(response.data, `/api/v1/history/${analysisId}`);
    if (typeof obj.deleted !== 'boolean') {
      throw new ApiClientError('Delete response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function submitHistoryFeedback(
  analysisId: string,
  payload: FeedbackCreateRequest,
): Promise<FeedbackResponse> {
  try {
    const response = await httpClient.post<FeedbackResponse>(
      `/api/v1/history/${encodeURIComponent(analysisId)}/feedback`,
      payload,
    );
    const obj = assertObject(response.data, `/api/v1/history/${analysisId}/feedback`);
    if (typeof obj.id !== 'string' || typeof obj.feedback_type !== 'string') {
      throw new ApiClientError('Feedback response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function registerUser(payload: RegisterRequest): Promise<AuthResponse> {
  try {
    const response = await httpClient.post<AuthResponse>('/api/v1/auth/register', payload);
    const obj = assertObject(response.data, '/api/v1/auth/register');
    if (typeof obj.access_token !== 'string' || !obj.user) {
      throw new ApiClientError('Registration response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function loginUser(payload: LoginRequest): Promise<AuthResponse> {
  try {
    const response = await httpClient.post<AuthResponse>('/api/v1/auth/login', payload);
    const obj = assertObject(response.data, '/api/v1/auth/login');
    if (typeof obj.access_token !== 'string' || !obj.user) {
      throw new ApiClientError('Login response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchCurrentUser(): Promise<UserProfile> {
  try {
    const response = await httpClient.get<UserProfile>('/api/v1/auth/me');
    const obj = assertObject(response.data, '/api/v1/auth/me');
    if (typeof obj.id !== 'string' || typeof obj.email !== 'string') {
      throw new ApiClientError('Current user response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchUserProfile(): Promise<UserProfile> {
  try {
    const response = await httpClient.get<UserProfile>('/api/v1/users/me');
    const obj = assertObject(response.data, '/api/v1/users/me');
    if (typeof obj.id !== 'string' || typeof obj.email !== 'string') {
      throw new ApiClientError('User profile response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function updateUserProfile(payload: UserUpdateRequest): Promise<UserProfile> {
  try {
    const response = await httpClient.patch<UserProfile>('/api/v1/users/me', payload);
    const obj = assertObject(response.data, '/api/v1/users/me');
    if (typeof obj.id !== 'string' || typeof obj.full_name !== 'string') {
      throw new ApiClientError('Updated profile response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function uploadUserAvatar(file: File): Promise<UserProfile> {
  try {
    const formData = new FormData();
    formData.append('file', file);
    const response = await httpClient.post<UserProfile>('/api/v1/users/me/avatar', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    const obj = assertObject(response.data, '/api/v1/users/me/avatar');
    if (typeof obj.id !== 'string' || typeof obj.full_name !== 'string') {
      throw new ApiClientError('Avatar upload response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function deleteUserAvatar(): Promise<UserProfile> {
  try {
    const response = await httpClient.delete<UserProfile>('/api/v1/users/me/avatar');
    const obj = assertObject(response.data, '/api/v1/users/me/avatar');
    if (typeof obj.id !== 'string' || typeof obj.full_name !== 'string') {
      throw new ApiClientError('Avatar delete response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function logoutUser(): Promise<LogoutResponse> {
  try {
    const response = await httpClient.post<LogoutResponse>('/api/v1/auth/logout');
    assertObject(response.data, '/api/v1/auth/logout');
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function changeUserPassword(
  payload: PasswordChangeRequest,
): Promise<PasswordChangeResponse> {
  try {
    const response = await httpClient.post<PasswordChangeResponse>(
      '/api/v1/users/me/password',
      payload,
    );
    const obj = assertObject(response.data, '/api/v1/users/me/password');
    if (typeof obj.access_token !== 'string' || !obj.user) {
      throw new ApiClientError('Password change response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchGoogleOAuthConfig(): Promise<GoogleConfigResponse> {
  try {
    const response = await httpClient.get<GoogleConfigResponse>('/api/v1/auth/google/config');
    const obj = assertObject(response.data, '/api/v1/auth/google/config');
    if (typeof obj.enabled !== 'boolean') {
      throw new ApiClientError('Google config response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function loginWithGoogle(payload: GoogleAuthRequest): Promise<AuthResponse> {
  try {
    const response = await httpClient.post<AuthResponse>('/api/v1/auth/google', payload);
    const obj = assertObject(response.data, '/api/v1/auth/google');
    if (typeof obj.access_token !== 'string' || !obj.user) {
      throw new ApiClientError('Google authentication response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchSupportNotes(): Promise<SupportNoteListResponse> {
  try {
    const response = await httpClient.get<SupportNoteListResponse>('/api/v1/support/notes');
    const obj = assertObject(response.data, '/api/v1/support/notes');
    if (!Array.isArray(obj.items) || typeof obj.total !== 'number') {
      throw new ApiClientError('Support notes response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function createSupportNote(
  payload: SupportNoteCreateRequest,
): Promise<SupportNoteItem> {
  try {
    const response = await httpClient.post<SupportNoteItem>('/api/v1/support/notes', payload);
    const obj = assertObject(response.data, '/api/v1/support/notes');
    if (typeof obj.id !== 'string' || typeof obj.message !== 'string') {
      throw new ApiClientError('Created support note response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function deleteSupportNote(noteId: string): Promise<DeleteSupportNoteResponse> {
  try {
    const response = await httpClient.delete<DeleteSupportNoteResponse>(
      `/api/v1/support/notes/${encodeURIComponent(noteId)}`,
    );
    const obj = assertObject(response.data, `/api/v1/support/notes/${noteId}`);
    if (typeof obj.deleted !== 'boolean') {
      throw new ApiClientError('Delete support note response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function analyzeFactCheck(
  payload: FactCheckAnalyzeRequest,
  options?: RequestOptions,
): Promise<FactCheckReportResponse> {
  try {
    const response = await httpClient.post<FactCheckReportResponse>(
      '/api/v1/fact-check/analyze',
      payload,
      {
        timeout: FACT_CHECK_TIMEOUT_MS,
        ...(options?.signal ? { signal: options.signal } : {}),
      },
    );
    const obj = assertObject(response.data, '/api/v1/fact-check/analyze');
    if (typeof obj.overall_verdict !== 'string' || !Array.isArray(obj.claims)) {
      throw new ApiClientError('Fact-check response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function analyzeFactCheckBatch(
  payload: EvidenceBatchRequest,
  options?: RequestOptions,
): Promise<EvidenceBatchResponse> {
  try {
    const response = await httpClient.post<EvidenceBatchResponse>(
      '/api/v1/fact-check/batch',
      payload,
      {
        timeout: FACT_CHECK_TIMEOUT_MS * 2,
        ...(options?.signal ? { signal: options.signal } : {}),
      },
    );
    const obj = assertObject(response.data, '/api/v1/fact-check/batch');
    if (!Array.isArray(obj.items) || typeof obj.total_requested !== 'number') {
      throw new ApiClientError('Evidence batch response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchFactCheckHistory(params: {
  page?: number;
  pageSize?: number;
  verdict?: FactCheckVerdict | '';
  analysisType?: string;
  search?: string;
  dateFrom?: string;
  dateTo?: string;
} = {}): Promise<FactCheckHistoryListResponse> {
  try {
    const query: Record<string, string | number> = {
      page: params.page ?? 1,
      page_size: params.pageSize ?? 10,
    };
    if (params.verdict) {
      query.verdict = params.verdict;
    }
    if (params.analysisType) {
      query.analysis_type = params.analysisType;
    }
    if (params.search && params.search.trim()) {
      query.search = params.search.trim();
    }
    if (params.dateFrom) {
      query.date_from = params.dateFrom;
    }
    if (params.dateTo) {
      query.date_to = params.dateTo;
    }
    const response = await httpClient.get<FactCheckHistoryListResponse>(
      '/api/v1/fact-check/history',
      { params: query },
    );
    const obj = assertObject(response.data, '/api/v1/fact-check/history');
    if (!Array.isArray(obj.items) || typeof obj.total !== 'number') {
      throw new ApiClientError('Fact-check history response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function fetchFactCheckReport(reportId: string): Promise<FactCheckReportResponse> {
  try {
    const response = await httpClient.get<FactCheckReportResponse>(
      `/api/v1/fact-check/history/${encodeURIComponent(reportId)}`,
    );
    const obj = assertObject(response.data, `/api/v1/fact-check/history/${reportId}`);
    if (typeof obj.overall_verdict !== 'string' || !Array.isArray(obj.claims)) {
      throw new ApiClientError('Fact-check report response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export async function deleteFactCheckReport(
  reportId: string,
): Promise<DeleteFactCheckReportResponse> {
  try {
    const response = await httpClient.delete<DeleteFactCheckReportResponse>(
      `/api/v1/fact-check/history/${encodeURIComponent(reportId)}`,
    );
    const obj = assertObject(response.data, `/api/v1/fact-check/history/${reportId}`);
    if (typeof obj.deleted !== 'boolean') {
      throw new ApiClientError('Delete fact-check response is missing required fields.', {
        code: 'INVALID_RESPONSE_SHAPE',
      });
    }
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}
