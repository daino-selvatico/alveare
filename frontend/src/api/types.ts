// Nomi brevi per i tipi generati da docs/contracts/openapi.json (`npm run gen:api`).
import type { components } from './schema.gen'

type S = components['schemas']

export type Device = S['Device']
export type InstalledModel = S['InstalledModel']
export type ModelPlacements = S['ModelPlacements']
export type CatalogEntry = S['CatalogEntry']
export type Slot = S['Slot']
export type Job = S['JobInfo']
export type Delegation = S['DelegationInfo']
export type WorkerStatus = S['WorkerStatus']
export type TokenInfo = S['TokenInfo']
export type ApiError = S['ApiError']

export type StateServerMessage = S['StateServerMessage']
export type SttClientMessage = S['SttClientMessage']
export type SttServerMessage = S['SttServerMessage']
export type TtsClientMessage = S['TtsClientMessage']
export type TtsServerMessage = S['TtsServerMessage']
export type LiveClientMessage = S['LiveClientMessage']
export type LiveServerMessage = S['LiveServerMessage']
export type BenchmarkResult = S['BenchmarkResult']
