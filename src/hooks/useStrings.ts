import { useState } from 'react'
import { getLangFromUrl, STRINGS } from '@/lib/i18n'

/** On-screen text for ?lang=ms|en. API and parent payloads stay in English. */
export function useStrings() {
  const [lang] = useState(getLangFromUrl)
  return STRINGS[lang]
}
