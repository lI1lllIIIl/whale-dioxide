// Read-only access to the production registry; never connects to Minecraft.
import { createInterface } from 'node:readline'
import { toolSpecs, validate } from '../src/tools.ts'

if (process.argv[2] === 'spec') {
  console.log(JSON.stringify(toolSpecs.map(spec => ({ type: 'function', function: spec }))))
} else {
  for await (const line of createInterface({ input: process.stdin })) {
    try {
      const call = JSON.parse(line)
      const spec = toolSpecs.find(spec => spec.name === call.name)
      if (!spec) throw new Error('unknown_tool')
      validate(spec.parameters, call.arguments)
      console.log(JSON.stringify({ valid: true }))
    } catch (error) {
      console.log(JSON.stringify({ valid: false, error: String(error) }))
    }
  }
}
