/**
 * 统一的 API 配置管理
 * 
 * 所有与后端通信的 API 端点都应通过此文件管理
 * 便于集中维护、修改和调试
 */

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8001';
export const API_RAG_URL = 'http://localhost:8002';
export const API_REPORT_URL = 'http://localhost:8003';

export const API_ENDPOINTS = {
  // 图像分析相关
  ANALYZE: `${API_BASE_URL}/analyze`,

  // RAG 检索相关
  RAG_RETRIEVE: `${API_RAG_URL}/rag/retrieve-similar-cases`,
  RAG_STATUS: `${API_RAG_URL}/rag/vector-db-status`,
  RAG_BUILD: `${API_RAG_URL}/rag/build-vector-db`,

  // Agent 相关
  AGENT_GENERATE_REPORT: `${API_REPORT_URL}/agent/generate-report`,

  // 统一检索
  UNIFIED_RETRIEVAL: `${API_RAG_URL}/unified-retrieval`,
} as const;

// 默认 API 请求配置
export const DEFAULT_API_HEADERS = {
  'Content-Type': 'application/json',
} as const;

/**
 * 类型定义：API 端点常量
 */
export type APIEndpoint = keyof typeof API_ENDPOINTS;