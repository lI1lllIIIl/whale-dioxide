export class AgentApiError extends Error {
  readonly code: string
  readonly details: Record<string, unknown>
  readonly status: number

  constructor(status: number, details: Record<string, unknown>) {
    super(typeof details.message === 'string' ? details.message : `Agent API returned HTTP ${status}`)
    this.name = 'AgentApiError'
    this.code = typeof details.code === 'string' ? details.code : 'invalid_response'
    this.details = details
    this.status = status
  }
}

/** Shared transport for loopback and remote Agent API calls. */
export class AgentHttpClient {
  readonly baseUrl: string
  readonly token?: string

  constructor(baseUrl: string, token?: string) {
    this.baseUrl = baseUrl.replace(/\/+$/, '')
    this.token = token
  }

  async call<T = unknown>(method: 'GET' | 'POST', path: string, body?: object, signal?: AbortSignal): Promise<T> {
    const headers: Record<string, string> = {}
    if (this.token) headers.Authorization = `Bearer ${this.token}`
    if (method === 'POST') headers['Content-Type'] = 'application/json'
    const response = await fetch(`${this.baseUrl}/${path.replace(/^\/+/, '')}`, {
      method, headers, body: method === 'POST' ? JSON.stringify(body ?? {}) : undefined,
      redirect: 'error', signal,
    })
    const payload = await response.json()
    if (response.ok && payload?.ok === true && Object.hasOwn(payload, 'result')) return payload.result as T
    throw new AgentApiError(response.status, payload?.error ?? {})
  }
}
