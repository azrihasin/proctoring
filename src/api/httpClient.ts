import axios from 'axios'
import { API_BASE_URL } from '@/lib/config'

/** The one HTTP client for the backend. Paths are relative to VITE_API_BASE_URL. */
export const http = axios.create({
  baseURL: API_BASE_URL,
})

/** Short, loggable description of a failed request. */
export function describeHttpError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    if (error.response) {
      const data = error.response.data
      const detail = typeof data === 'string' ? data : data ? JSON.stringify(data) : error.message
      return `HTTP ${error.response.status}: ${detail}`
    }
    return error.message
  }
  return error instanceof Error ? error.message : String(error)
}
