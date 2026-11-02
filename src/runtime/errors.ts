export class ActionError extends Error {
  code: string
  details?: unknown
  constructor(code: string, message: string, details?: unknown) {
    super(message)
    this.name = 'ActionError'
    this.code = code
    this.details = details
  }
}

export function failure(error: unknown) {
  if (error instanceof ActionError) return { code: error.code, message: error.message, details: error.details }
  return { code: 'execution_error', message: error instanceof Error ? error.message : String(error) }
}
