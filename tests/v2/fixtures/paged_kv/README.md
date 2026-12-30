# Private page-authority recording v1

`private_ownership_v1.txt` records actual PMA-issued CPU pool inputs and observed
results, captured by `PhysicalMemoryAuthority.PagePoolRecordedUnpublishedOwnershipReplay`.
The initial pool is explicitly empty with zero frame/request generations. A new
process binds its own pool incarnation to the trace's single pool namespace;
frame indices, frame generations and every accept/refuse result are compared
exactly. No KV payload or native access readiness exists in this trace.

Capture evidence: `CB-checkpoints/paged-p1-recording.rcAtQ6`, on implementation
base `a0b69f633` plus the preserved uncommitted P1 prototype. This is a small
controller fixture, not a model corpus or a qualification receipt. The recording
is not rewritten by normal Unit or preflight runs. Diagnostic recording requires
explicit `LLAMINAR_RECORD_PRIVATE_PAGE_TRACE` and a destination path; changing
expected results requires inspection and independent review, never automatic
rebaselining of a failed replay.

The sequence holds one private-frame pin beyond request retirement, observes
continued admission pressure, releases the final pin, then observes the same
frame under a newer incarnation. It preserves a peer throughout. `private_append_v1.txt` extends the recorded sequence with actual synchronous
CPU byte append plans and immutable byte publications. Capture evidence:
`CB-checkpoints/paged-p1-append-recording.1bKRNr`. It records refusal while a
completed publication is pinned, an aborted append whose written suffix never
becomes visible, correction at the original valid end under a non-reused content
version, and a byte publication surviving request retirement. The original
ownership-only trace remains unchanged.

`private_sharing_v1.txt` records a shared page with several references: its frame
stays occupied after the request and every reference but the last have gone, and
is assigned again after that. It was recorded anew when copy-on-write, adoption
and registered readers left the pool, because no production code used them; the
recording of the readers was deleted with them. Capture requires
`LLAMINAR_RECORD_PRIVATE_SHARE_TRACE`.

CMake embeds these small retained fixtures into the test binary, so
installed compiler/source-free runners do not depend on builder-local paths.

Logical KV-table/operation-readable views, tentative verifier
causality, native access/transfer completion and GPU traces remain separate
future requirements. The raw-byte publication trace does not qualify a native
KV codec, append kernel or attention consumer.

## Bounded CPU table-controller recording

`private_tables_v2.txt` records actual PMA/page-table inputs and observations:
explicit empty request/frame/bank generations, native little-endian FP32 bytes,
two immutable versions, bank pressure, bounded borrowers, closure and original
referent reads after publisher retirement. Aborted preparation burns version3;
the next publication is version4. Private-frame return converts occupied storage
to the original live request's growth only on real final-pin retirement. A later
panel retires the original request, reuses its request record and verifies an old
pin completion does not credit the replacement.

Capture: `CB-checkpoints/paged-table-controller-recording-r2.2EQ6hF`. This extends
`paged-table-controller-recording.orSXd3` with request-record reuse, not changed
expectations for old inputs. All v1 fixtures remain unchanged. Explicit capture
requires `LLAMINAR_RECORD_PRIVATE_TABLE_TRACE`; ordinary replay never writes
expected observations. Altered version/credit/borrower observations and missing
initial/terminal state are rejected. This is controller/native-address replay,
not attention-output, model, COW, transfer or serving-admission qualification.

## Native FP32 attention recording

`attention_fp32_v1.txt` records actual query/key/value bit patterns, initial
empty pool geometry, logical-to-physical frame order and native optimized
attention output bits. Capture: `CB-checkpoints/paged-fp32-kernel-recording.tOAwPi`,
using the uncommitted native paged implementation over base `7d58769f3`.
The capture verified byte equality with the original contiguous kernel before
saving the observed paged output. The stored text removes only trailing line
spaces from the retained capture; every geometry/input/output token is unchanged.
The diagnostic writer now emits that whitespace-clean framing directly. The
fixed panel uses nonconstant K/V data
with exact cancelling key scores; broader nonzero-score/shape checks remain in
the native sweep. It is not evidence of cross-ISA or all-format qualification.

Ordinary replay reads build-embedded fixture bytes, never regenerates expected
output, and rejects missing initial state, incompatible policy/geometry,
malformed bit vectors or trailing/truncated data before execution. Explicit
capture requires `LLAMINAR_RECORD_PAGED_FP32_TRACE` plus a destination path.
The schema's fixed panel geometry restricts this recording, not engine support.
