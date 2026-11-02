import type { Message, ModelPort, ToolSpec, ModelReply, ToolCall } from '../contracts.ts'
import type { Config } from '../config.ts'
import { ActionError } from '../runtime/errors.ts'

export class ChatModel implements ModelPort {
  endpoint: string
  model: string
  key: string | undefined
  options: Config['model']
  request: typeof fetch

  constructor(options: Config['model'], env: NodeJS.ProcessEnv = process.env, request: typeof fetch = fetch) {
    this.options = options
    this.endpoint = env[options.endpoint_env] ?? ''
    this.model = env[options.model_env] ?? ''
    this.key = env[options.api_key_env]
    this.request = request
    if (!this.endpoint || !this.model) throw new ActionError('model_not_configured', `Set ${options.endpoint_env} and ${options.model_env} on the experiment host`)
    const endpoint = new URL(this.endpoint)
    if (!['https:', 'http:'].includes(endpoint.protocol) || endpoint.username || endpoint.password || endpoint.search) {
      throw new ActionError('invalid_endpoint', 'Use a full HTTP(S) chat/completions URL; credentials belong in an environment variable')
    }
  }

  async complete(messages: Message[], tools: ToolSpec[], parent: AbortSignal): Promise<ModelReply> {
    parent.throwIfAborted()
    const signal = AbortSignal.any([parent, AbortSignal.timeout(this.options.timeout_ms)])
    let response: Response
    try {
      response = await this.request(this.endpoint, {
        method: 'POST', signal,
        headers: { 'Content-Type': 'application/json', ...(this.key ? { Authorization: `Bearer ${this.key}` } : {}) },
        body: JSON.stringify({ model: this.model, messages,
          tools: tools.map(tool => ({ type: 'function', function: { ...tool, strict: true } })),
          tool_choice: 'auto', parallel_tool_calls: false, max_completion_tokens: this.options.max_completion_tokens }),
      })
    } catch {
      if (parent.aborted) throw parent.reason
      throw new ActionError(signal.aborted ? 'model_timeout' : 'model_connection_error', 'Model request failed; no automatic retry was made')
    }
    parent.throwIfAborted()
    if (!response.ok) throw new ActionError('model_http_error', `Model endpoint returned HTTP ${response.status}`)
    const body = await response.json()
    parent.throwIfAborted()
    const message = body.choices?.[0]?.message
    if (!message || message.role !== 'assistant' || !(message.content === null || typeof message.content === 'string')) {
      throw new ActionError('invalid_model_response', 'Expected an assistant message with string or null content')
    }
    const calls = message.tool_calls
    if (calls !== undefined && calls !== null && (!Array.isArray(calls) || calls.length > 8 || calls.some(call =>
      !call || call.type !== 'function' || typeof call.id !== 'string' || !call.id ||
      typeof call.function?.name !== 'string' || typeof call.function?.arguments !== 'string'))) {
      throw new ActionError('invalid_model_response', 'Malformed function calls')
    }
    if (Array.isArray(calls) && new Set(calls.map(call => call.id)).size !== calls.length) {
      throw new ActionError('invalid_model_response', 'Duplicate function call IDs in model response')
    }
    const usage = Object.fromEntries(['prompt_tokens', 'completion_tokens', 'total_tokens'].flatMap(key =>
      Number.isSafeInteger(body.usage?.[key]) && body.usage[key] >= 0 ? [[key, body.usage[key]]] : []))
    return { ...(typeof body.model === 'string' ? { resolved_model: body.model } : {}),
      ...(typeof body.id === 'string' ? { response_id: body.id } : {}),
      message: { role: 'assistant', content: message.content,
      ...(calls?.length ? { tool_calls: calls.map((call: ToolCall) => ({ id: call.id, type: 'function',
        function: { name: call.function.name, arguments: call.function.arguments } })) } : {}) }, usage }
  }
}
