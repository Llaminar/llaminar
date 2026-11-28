# UMA Single-Physical-Budget Observation — Design Record (P3, no code)

**Date:** 2026-11-28 · **Status:** design record only. No implementation, no stubs,
no invented defaults (maxims: implement directly or fail hard; unobserved is
unqualified — the reviewer disposition for this line is exactly that).

## Problem

Design §4.3 and plan §5.3 require: *"Observe real UMA physical domains, omit
redundant retained RAM copies and retain bounded I/O staging"* and the test
line *"UMA single accounting versus genuine duplicate allocations"*.

Today a pooled-KV instance admits one `PhysicalMemoryAuthority` BOM for the
pool (CPU host RAM). Retained tiers (RAM off/auto/cap) and the composed
GPU/RAM/disk route were designed for **discrete** physical domains (a GPU's
memory is one domain, host RAM another). A system whose pool and host RAM are
**one physical memory domain** (e.g. UMA devices exposing a single backing
store, or a unified-memory device whose host-mapped allocation is the same
physical bytes) must NOT be charged twice: a "RAM retained copy" is
redundant when the L1 pool and the retained tier are the same physical bytes.

Being asked to account "distinct allocations and required I/O staging" means
the observation boundary must be typed and authoritative — never a frontend
heuristic (the absent-code rule: `UMAPhysicalDomain` exists in neither this
tree nor upstream; nothing may be invented to make tests pass).

## What exists (authoritative state)

- `PhysicalMemoryAuthority`: the single admission/release ledger (BOM inputs
  only; per-user count/byte-provenance).
- `PagedKVPoolGeometry`/`PagedKVInstancePlan`: one instance = one admitted
  consumer (table metadata + pool frames from one remaining budget).
- `PagedKVTierConfig`: pool (auto/cap), host retained (off/auto/cap), disk
  (enabled/finite quota + journal + dir), retention-class ceiling. The host
  tier control is **consumed only by the discrete GPU/RAM route** — on the CPU
  pooled route it is refused precisely since R54c (inert controls are
  capability grants).
- `CPUStoragePlacement`/`UMAPhysicalDomain`-equivalent: **none** — no
  physical-domain identity abstraction exists yet in this tree.

## Typed observation boundary (what a future implementation must provide)

1. **One physical-domain observation type** owned by the backend/probe layer
   (e.g. `PhysicalDomainIdentity { kind: DiscreteHost|DiscreteDevice|Unified;
   stable_device_id; host_backing: bool; shared_pool_backing: bool }`),
   produced by REAL observation (`numa`/device-driver/hwloc-style sysfs and
   driver queries) at admission time — never inferred from a device count,
   a name, or a heuristic. An observation that cannot be made is **absent**:
   admission fails with a precise "unobserved physical domain" diagnostic
   rather than assuming discrete or unified.

2. **One BOM contributor** (`PhysicalMemoryAuthority` typed inputs) that
   receives the observed domain identity and computes the retained-tier
   omission: when the pool and the retained tier share the SAME physical
   bytes (unified), the retained RAM tier BOM is **omitted** (not zeroed and
   not double-charged), while distinct allocations (discrete device memory,
   host staging buffers, disk I/O staging) remain separately accounted AND
   the I/O staging is **bounded** (finite admitted staging bytes, not
   unbounded queues). A genuine duplicate allocation across distinct domains
   stays charged per domain (never thanked by "UMA" naming).

3. **One admission checker** that refuses a contradictory intent (e.g. a
   unified domain with an explicit host retained cap that would create a
   redundant copy) with the precise diagnostic, instead of accepting both and
   double-accounting.

## What real hardware must prove (qualification evidence)

- A UMA-style machine (or a device exposing unified host backing): observed
  domain identity is exactly what the driver reports; a single pool admission
  + retained tier does NOT double-charge bytes; the I/O staging remains
  finite and admitted.
- A discrete machine (control): two distinct domains keep two charges; the
  current behavior is unchanged; the host-tier refusal on CPU (R54c) holds.
- The test line "UMA single accounting versus genuine duplicate allocations":
  one unified observation → one charge; a real discrete duplicate → two
  charges. No inference from names/counts.
- Device-free unit coverage is permitted ONLY for the typed intent/decision
  functions consumed by the admission path (with explicit unobserved
  refusals), never for the observation itself.

## Blocked until

1. A real UMA-capable host/device is available for observation, or
2. The owner assigns a different physical-domain authority.

Until then: no code, no stubs; the P3 exit remains open on this line; the
remaining P3/P2 model-gated and GPU lines are separately tracked.
