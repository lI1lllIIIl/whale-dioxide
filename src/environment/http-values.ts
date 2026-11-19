import { Vec3 } from 'vec3'
import type { Position } from '../contracts.ts'
import { ActionError } from '../runtime/errors.ts'

export type Body = Record<string, unknown>
export const isObject = (value: unknown): value is Body => value !== null && typeof value === 'object' && !Array.isArray(value)
export const badArgs = (message: string) => new ActionError('bad_args', message)
export const round = (value: number) => Math.round(value * 10) / 10
export const pos = ({ x, y, z }: Position) => [round(x), round(y), round(z)]
export const air = new Set(['air', 'cave_air', 'void_air'])

export function position(body: Body): Vec3 {
  const coordinates = Object.hasOwn(body, 'pos') ? body.pos : [body.x, body.y, body.z]
  if (!Array.isArray(coordinates) || coordinates.length !== 3 || !coordinates.every(Number.isFinite)) {
    throw badArgs('Expected pos: [x, y, z] or numeric x, y, z')
  }
  return new Vec3(coordinates[0], coordinates[1], coordinates[2])
}

export function number(value: unknown, field: string, min: number, max: number, integer = true): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
    throw badArgs(`${field} must be a ${integer ? 'whole ' : ''}number from ${min} to ${max}`)
  }
  return value
}

export function name(value: unknown, field: string): string {
  if (typeof value !== 'string' || !value.trim()) throw badArgs(`${field} must be a non-empty string`)
  return value
}

export const registryName = (value: string) => value.replace(/^minecraft:/, '')
