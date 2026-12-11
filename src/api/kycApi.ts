import axios from 'axios'
import { http } from '@/api/httpClient'

/**
 * GET /kyc/getPhoto for the candidate's KYC selfie. Returns the raw response
 * body: a base64 string, or JSON wrapping one (see useFaceProctoring).
 */
export async function fetchKycSelfie(sessionId: string): Promise<string> {
  try {
    const res = await http.get<string>(
      `/kyc/getPhoto?sessionId=${encodeURIComponent(sessionId)}&photoType=selfie`,
      { responseType: 'text' },
    )
    return res.data
  } catch (error) {
    if (axios.isAxiosError(error) && error.response) {
      throw new Error(`KYC getPhoto failed: ${error.response.status} ${error.response.statusText}`)
    }
    throw error
  }
}
